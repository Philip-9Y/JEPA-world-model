"""Independent real training entry for the studio software.

Tasks:
  visual : train M2.25b six-class ObjectEncoder on the 128x128 object-centric
           images; saves checkpoints in the exact format VisualClassifier loads.
  world  : train the M2.42-style action-conditioned one-step state world model on
           A/B/C layouts, validate on unseen layout D. This is a research
           predictor; it is NOT wired into live planning (M2.43/44 failed).

Writes: latest.pt, best.pt, metrics.jsonl, manifest.json.

Commands:
  python -m experiments.studio.train_worker --task visual --epochs 40 --seed 0
  python -m experiments.studio.train_worker --task world --epochs 100 --seed 0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.m2_sim.reach_baseline import ROOT
from experiments.m2_sim.train_m2_22_size_world import SPECS
from experiments.m2_sim.train_m2_25_visual_object_id import ObjectEncoder
from experiments.m2_sim.train_m2_42_multilayout_world import World

ROOT_RUNS = ROOT / "experiments/m2_sim/runs"
DEFAULT_VIS_OUT = ROOT_RUNS / "train_visual"
DEFAULT_WORLD_OUT = ROOT_RUNS / "train_world"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _git_commit() -> str:
    import subprocess
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _append_metric(path: Path, rec: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()


def _manifest(task: str, out: Path, args: dict, train_seeds, val_seeds, test_seeds, notes: str) -> dict:
    best = out / "best.pt"
    latest = out / "latest.pt"
    m = {
        "run_id": out.name, "task": task, "created_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(), "args": args,
        "train_seeds": list(train_seeds), "val_seeds": list(val_seeds), "test_seeds": list(test_seeds),
        "checkpoint_latest": str(latest.relative_to(ROOT)).replace("\\", "/") if latest.exists() else None,
        "checkpoint_best": str(best.relative_to(ROOT)).replace("\\", "/") if best.exists() else None,
        "checkpoint_sha256": _sha256(best) if best.exists() else None,
        "notes": notes,
    }
    (out / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return m


def _metrics_for_visual(model: ObjectEncoder, x: torch.Tensor, y: torch.Tensor, device) -> tuple[float, float]:
    model.eval(); correct = 0; n = len(y); preds = []
    with torch.inference_mode():
        for i in range(0, n, 128):
            _, lg, _ = model(x[i:i + 128].to(device)); preds.append(lg.argmax(1).cpu())
    p = torch.cat(preds); correct = int((p == y).sum())
    recalls = []
    for c in range(len(SPECS)):
        m = (y == c); tp = int((p[m] == c).sum()); nn_ = int(m.sum()); recalls.append(tp / nn_ if nn_ else 0.0)
    # macro F1
    f1s = []
    for c in range(len(SPECS)):
        m = (y == c); tp = int((p[m] == c).sum()); fp = int(((p == c) & (y != c)).sum()); fn = int(m.sum()) - tp
        f1 = 2 * tp / max(1, 2 * tp + fp + fn); f1s.append(f1)
    return correct / max(1, n), float(np.mean(f1s))


def train_visual(epochs: int = 40, seed: int = 0, out: Path | None = None,
                 callback: Callable[[dict], None] | None = None, stop_event=None, device: str | None = None) -> dict:
    """Real training of six-class visual classifier. Same data/architecture as M2.25b."""
    out = Path(out) if out else DEFAULT_VIS_OUT
    if not out.is_absolute(): out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    da = np.load(ROOT / "experiments/m2_sim/data/m2_25_objectcentric_rgb.npz", allow_pickle=False)
    cur = da["cur"]; spec = da["spec"].astype(np.int64); train_mask = da["train_mask"].astype(bool)
    tr_idx = np.nonzero(train_mask)[0]; va_idx = np.nonzero(~train_mask)[0]
    tr_x = torch.tensor(cur[tr_idx], dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    va_x = torch.tensor(cur[va_idx], dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    tr_y = torch.tensor(spec[tr_idx], dtype=torch.long); va_y = torch.tensor(spec[va_idx], dtype=torch.long)
    attrs = torch.tensor([[*([SPECS[int(s)][1] / .04, *SPECS[int(s)][4]])] for s in spec.tolist()], dtype=torch.float32)
    tr_a = attrs[tr_idx]; va_a = attrs[va_idx]
    torch.manual_seed(seed); np.random.seed(seed); model = ObjectEncoder(latent=32).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    counts = torch.bincount(tr_y, minlength=6).float(); cw = (len(tr_y) / (6 * counts.clamp(min=1))).to(dev)
    ce = nn.CrossEntropyLoss(weight=cw)
    metrics_path = out / "metrics.jsonl"; metrics_path.write_text("", encoding="utf-8")
    best = {"val_acc": -1.0, "epoch": -1}; hist = []; t0 = time.perf_counter()
    for ep in range(1, int(epochs) + 1):
        if stop_event is not None and stop_event.is_set():
            break
        model.train(); perm = torch.randperm(len(tr_x)); losses = []; correct = 0
        for i in range(0, len(tr_x), 32):
            ii = perm[i:i + 32]; xx = tr_x[ii].to(dev)
            # brightness/contrast augmentation, exactly the M2.25 recipe
            b = torch.empty(xx.size(0), 1, 1, 1, device=dev).uniform_(.85, 1.15)
            c = torch.empty(xx.size(0), 1, 1, 1, device=dev).uniform_(.85, 1.15)
            xx = torch.clamp((xx - .5) * c + .5 * b, 0, 1)
            yy = tr_y[ii].to(dev); aa = tr_a[ii].to(dev)
            _, logits, pred_attr = model(xx)
            loss = ce(logits, yy) + 2.0 * F.mse_loss(pred_attr[:, 0], aa[:, 0]) + F.mse_loss(pred_attr[:, 1:], aa[:, 1:])
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(float(loss.detach())); correct += int((logits.argmax(1) == yy).sum())
        # validation loss
        model.eval(); vloss = [];
        with torch.inference_mode():
            for i in range(0, len(va_x), 128):
                _, lg, pa = model(va_x[i:i + 128].to(dev)); vloss.append(float((ce(lg, va_y[i:i + 128].to(dev)) + 2.0 * F.mse_loss(pa[:, 0], va_a[i:i + 128].to(dev)[:, 0]) + F.mse_loss(pa[:, 1:], va_a[i:i + 128].to(dev)[:, 1:])).detach()))
        vloss_mean = float(np.mean(vloss)); v_acc, v_f1 = _metrics_for_visual(model, va_x, va_y, dev)
        rec = {"epoch": ep, "train_loss": float(np.mean(losses)), "train_acc": correct / len(tr_x),
               "val_loss": vloss_mean, "val_acc": v_acc, "val_macro_f1": v_f1,
               "elapsed_s": time.perf_counter() - t0, "task": "visual", "seed": seed}
        _append_metric(metrics_path, rec); hist.append(rec)
        torch.save({"encoder": model.encoder.state_dict(), "cls_head": model.cls.state_dict(),
                    "attr_head": model.attr.state_dict(), "classes": [s[0] for s in SPECS],
                    "config": {"latent": 32}, "epoch": ep, "val_acc": v_acc, "val_macro_f1": v_f1,
                    "task": "visual_m2_25b_studio", "seed": seed}, out / "latest.pt")
        if v_acc > best["val_acc"]:
            best = {"val_acc": v_acc, "val_macro_f1": v_f1, "epoch": ep, "val_loss": vloss_mean}
            torch.save({"encoder": model.encoder.state_dict(), "cls_head": model.cls.state_dict(),
                        "attr_head": model.attr.state_dict(), "classes": [s[0] for s in SPECS],
                        "config": {"latent": 32}, "epoch": ep, "val_acc": v_acc, "val_macro_f1": v_f1,
                        "task": "visual_m2_25b_studio", "seed": seed}, out / "best.pt")
        if callback: callback(rec)
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(f"[visual] epoch {ep:02d}/{epochs}: train_loss={rec['train_loss']:.4f} train_acc={rec['train_acc']:.3f} val_acc={v_acc:.3f} macroF1={v_f1:.3f} best={best['val_acc']:.3f}@{best['epoch']}", flush=True)
    summary = {"task": "visual", "epochs": len(hist), "best": best, "out": str(out), "history": hist}
    (out / "result.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # no trajectory-isolated split available in this old 128px asset; be explicit
    _manifest("visual_m2_25b", out, {"epochs": epochs, "seed": seed},
              train_seeds=[], val_seeds=[], test_seeds=[],
              notes=("m2_25_objectcentric_rgb.npz provided train_mask (image-hash 80/20 split). "
                     "This is NOT trajectory-isolated and all six classes are seen; do not use as new-object generalization evidence."))
    return summary


def train_world(epochs: int = 100, seed: int = 0, out: Path | None = None,
                callback: Callable[[dict], None] | None = None, stop_event=None, device: str | None = None) -> dict:
    """M2.42-style action-conditioned one-step state predictor on A/B/C layouts; val D layout."""
    out = Path(out) if out else DEFAULT_WORLD_OUT
    if not out.is_absolute(): out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    d = np.load(ROOT / "experiments/m2_sim/data/m2_41_multilayout_teacher.npz", allow_pickle=False)
    S = d["states"].astype(np.float32); A = d["actions"].astype(np.float32); lnames = [str(x) for x in d["layout_names"]]
    trL = [lnames.index(x) for x in ["A", "B", "C"]]; teL = [lnames.index("D")]
    Str, Atr, Ste, Ate = S[trL], A[trL], S[teL], A[teL]
    Xtr_s = Str[:, :, :-1, :].reshape(-1, 127); Xtr_a = Atr[:, :, :-1, :].reshape(-1, 5); Ytr = Str[:, :, 1:, :].reshape(-1, 127)
    Xte_s = Ste[:, :, :-1, :].reshape(-1, 127); Xte_a = Ate[:, :, :-1, :].reshape(-1, 5); Yte = Ste[:, :, 1:, :].reshape(-1, 127)
    sm = Xtr_s.mean(0); ss = Xtr_s.std(0) + 1e-6; am = Xtr_a.mean(0); ast = Xtr_a.std(0) + 1e-6
    s0 = (Xtr_s - sm) / ss; a0 = (Xtr_a - am) / ast; sn = (Ytr - sm) / ss
    s1 = (Xte_s - sm) / ss; a1 = (Xte_a - am) / ast; sn1 = (Yte - sm) / ss
    Xtr = torch.tensor(np.concatenate([s0, a0], 1)).to(dev); dtr = torch.tensor(sn - s0).to(dev)
    Xte = torch.tensor(np.concatenate([s1, a1], 1)).to(dev); dte = torch.tensor(sn1 - s1).to(dev)
    pers = float(((sn1 - s1) ** 2).mean())
    torch.manual_seed(seed); model = World().to(dev); opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    metrics_path = out / "metrics.jsonl"; metrics_path.write_text("", encoding="utf-8")
    best = {"val_mse": 1e9, "epoch": -1}; hist = []; t0 = time.perf_counter()
    for ep in range(1, int(epochs) + 1):
        if stop_event is not None and stop_event.is_set(): break
        model.train(); perm = torch.randperm(len(Xtr), device=dev); losses = []
        for i in range(0, len(perm), 256):
            ii = perm[i:i + 256]; loss = F.mse_loss(model(Xtr[ii]), dtr[ii]); opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach()))
        model.eval()
        with torch.inference_mode(): vmse = float(F.mse_loss(model(Xte), dte).item())
        rec = {"epoch": ep, "train_delta_mse": float(np.mean(losses)), "val_D_delta_mse": vmse,
               "persistence_D": pers, "elapsed_s": time.perf_counter() - t0, "task": "world", "seed": seed}
        _append_metric(metrics_path, rec); hist.append(rec)
        ck = {"model": model.state_dict(), "sm": sm, "ss": ss, "am": am, "ast": ast,
              "epoch": ep, "val_D_delta_mse": vmse, "task": "world_m2_42_studio", "seed": seed}
        torch.save(ck, out / "latest.pt")
        if vmse < best["val_mse"]:
            best = {"val_mse": vmse, "epoch": ep}; torch.save(ck, out / "best.pt")
        if callback: callback(rec)
        if ep == 1 or ep % 20 == 0 or ep == epochs:
            print(f"[world] epoch {ep:03d}/{epochs}: train_delta_mse={rec['train_delta_mse']:.5f} val_D={vmse:.5f} persistence_D={pers:.5f} best={best['val_mse']:.5f}@{best['epoch']}", flush=True)
    summary = {"task": "world", "epochs": len(hist), "best": best, "out": str(out), "history": hist,
               "layout_split": "train A/B/C, val D", "persistence_val_D": pers}
    (out / "result.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _manifest("world_m2_42", out, {"epochs": epochs, "seed": seed}, train_seeds=[], val_seeds=[], test_seeds=[],
              notes=("train layouts A/B/C; val layout D; states/actions from m2_41_multilayout_teacher.npz. "
                     "One-step research predictor only; NOT wired into live planning (M2.43/44 failed)."))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Independent training worker for studio software")
    ap.add_argument("--task", choices=["visual", "world"], default="visual")
    ap.add_argument("--epochs", type=int, default=None); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None); ap.add_argument("--device", default=None)
    a = ap.parse_args()
    if a.task == "visual":
        train_visual(epochs=a.epochs or 40, seed=a.seed, out=a.out or DEFAULT_VIS_OUT, device=a.device)
    else:
        train_world(epochs=a.epochs or 100, seed=a.seed, out=a.out or DEFAULT_WORLD_OUT, device=a.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
