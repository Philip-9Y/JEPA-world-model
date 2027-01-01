"""M2.9b: train SkillGateNet MLP (state23 -> 4 actions) by distilling M2.8 teacher."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .plan_m2_3 import ACTION_NAMES
from .reach_baseline import REPORTS_DIR, ROOT


class SkillGateNet(nn.Module):
    def __init__(self, in_dim: int = 23, hidden: int = 64, n_actions: int = 4):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, n_actions))

    def forward(self, x):
        return self.net(x)


def classification_metrics(logits: np.ndarray, y: np.ndarray) -> dict:
    pred = np.argmax(logits, axis=1); y = y.astype(np.int64); cm = np.zeros((4, 4), dtype=np.int64)
    for a, b in zip(y, pred): cm[a, b] += 1
    per = {}; recalls = []
    for i, name in enumerate(ACTION_NAMES):
        sup = int(cm[i].sum()); cor = int(cm[i, i]); rec = cor / sup if sup else 0.0; recalls.append(rec)
        per[name] = {"support": sup, "correct": cor, "recall": rec}
    return {"accuracy": float((pred == y).mean()), "macro_recall": float(np.mean(recalls)), "per_class": per, "confusion_rows_true_cols_pred": cm.tolist()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=ROOT / "experiments/m2_sim/data/m2_9_policy_bc_dataset.npz")
    ap.add_argument("--out", type=Path, default=REPORTS_DIR / "m2_9_policy_train_results.json")
    ap.add_argument("--ckpt-dir", type=Path, default=ROOT / "experiments/m2_sim/runs/m2_9_skill_policy")
    ap.add_argument("--epochs", type=int, default=120); ap.add_argument("--batch", type=int, default=64); ap.add_argument("--hidden", type=int, default=64); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args(); torch.set_num_threads(4); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = np.load(args.dataset, allow_pickle=False); X = d["states"].astype(np.float32); A = d["actions"].astype(np.int64); tr = d["is_train"].astype(bool)
    assert X.ndim == 2 and X.shape[1] == 23 and len(X) == len(A) == len(tr) and tr.sum() > 0 and (~tr).sum() > 0
    mean = X[tr].mean(0); std = X[tr].std(0).clip(1e-3); Xn = (X - mean) / std
    xt = torch.from_numpy(Xn[tr]); at = torch.from_numpy(A[tr]); xv = torch.from_numpy(Xn[~tr]); av = torch.from_numpy(A[~tr]); yv_np = A[~tr]
    print(f"device={device} train={len(xt)} val={len(xv)} | train_counts={np.bincount(A[tr],minlength=4).tolist()} val_counts={np.bincount(A[~tr],minlength=4).tolist()} | MLP 23->{args.hidden}->{args.hidden}->4 CrossEntropy | epochs={args.epochs} batch={args.batch} seeds={args.seeds}", flush=True)
    rows = []; started = time.perf_counter(); args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        torch.manual_seed(seed); np.random.seed(seed); model = SkillGateNet(23, args.hidden, 4).to(device); nparams = int(sum(p.numel() for p in model.parameters()))
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4); lossfn = nn.CrossEntropyLoss(); x_tr = xt.to(device); y_tr = at.to(device); x_va = xv.to(device); y_va = av.to(device)
        t0 = time.perf_counter(); hist = []; best_val = 1e9; best_state = None
        for epoch in range(args.epochs):
            model.train(); perm = torch.randperm(len(x_tr), device=device); losses = []
            for i in range(0, len(x_tr), args.batch):
                idx = perm[i:i+args.batch]; logits = model(x_tr[idx]); loss = lossfn(logits, y_tr[idx]); opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach()))
            model.eval()
            with torch.no_grad():
                va_logits = model(x_va); va_loss = float(lossfn(va_logits, y_va).item()); vm = classification_metrics(va_logits.cpu().numpy(), yv_np)
            rec = {"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "val_loss": va_loss, "val_acc": vm["accuracy"], "val_macro_recall": vm["macro_recall"]}; hist.append(rec)
            if epoch == 0 or (epoch + 1) % 20 == 0 or epoch == args.epochs - 1: print(f"seed {seed} epoch {epoch+1:03d}/{args.epochs}: train_loss={rec['train_loss']:.4f} val_loss={va_loss:.4f} val_acc={vm['accuracy']:.4f} macro_recall={vm['macro_recall']:.4f}", flush=True)
        elapsed = time.perf_counter() - t0; model.eval()
        with torch.no_grad(): va_logits = model(x_va).cpu().numpy()
        metrics = classification_metrics(va_logits, yv_np); ckpt = args.ckpt_dir / f"m2_9_skill_gate_seed{seed}.pt"
        torch.save({"state_dict": model.state_dict(), "state_mean": torch.from_numpy(mean), "state_std": torch.from_numpy(std), "config": {"in_dim": 23, "hidden": args.hidden, "n_actions": 4}, "seed": seed}, ckpt)
        rows.append({"seed": seed, "params": nparams, "epochs": args.epochs, "batch": args.batch, "hidden": args.hidden, "train_seconds": elapsed, "val": metrics, "history": hist, "checkpoint": str(ckpt.relative_to(ROOT)).replace("\\", "/"), "checkpoint_bytes": ckpt.stat().st_size, "checkpoint_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest()})
        print(f"seed {seed} final: acc={metrics['accuracy']:.4f} macro_recall={metrics['macro_recall']:.4f} per_class={metrics['per_class']} confusion={metrics['confusion_rows_true_cols_pred']} params={nparams} train={elapsed:.2f}s", flush=True)
    def avg(key): return float(np.mean([r["val"][key] for r in rows]))
    payload = {"stage": "M2.9b", "protocol": "reports/M2_9_学习四动作技能策略方案.md", "scope": "SkillGateNet MLP multi-class imitation of M2.8 teacher (state23 -> hover/descend/close/lift); NOT JEPA planner or RL", "seeds": args.seeds, "epochs": args.epochs, "batch_size": args.batch, "hidden": args.hidden, "params": rows[0]["params"], "loss": "CrossEntropyLoss", "optimizer": "Adam lr=1e-3 weight_decay=1e-4", "train_n": int(tr.sum()), "val_n": int((~tr).sum()), "train_targets": [0,1,2,3,4,5,6,7], "val_targets": [8,9,10,11], "results": rows, "mean_val_accuracy": avg("accuracy"), "mean_val_macro_recall": avg("macro_recall"), "wall_seconds_total": time.perf_counter() - started}
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out} | mean val acc={payload['mean_val_accuracy']:.4f} macro_recall={payload['mean_val_macro_recall']:.4f} | wall={payload['wall_seconds_total']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
