"""M2.10a: train a tiny goal-value head on FROZEN M2.5 JEPA target latents.

The JEPA encoder/target/predictor are not modified. Label = M2.8 absolute-success
lift-readiness of the real state. Output: how lift-ready the current JEPA latent is.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .reach_baseline import REPORTS_DIR, ROOT
from .train_m2_2 import StateEncoder
from .train_m2_7_readiness import binary_metrics


class JepaGoalValueNet(nn.Module):
    def __init__(self, latent_dim: int = 16, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, z):
        return self.net(z).squeeze(-1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPORTS_DIR / "m2_10_value_results.json")
    ap.add_argument("--ckpt-dir", type=Path, default=ROOT / "experiments/m2_sim/runs")
    ap.add_argument("--epochs", type=int, default=80); ap.add_argument("--batch", type=int, default=256); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args(); torch.set_num_threads(4); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    branch = np.load(ROOT / "experiments/m2_sim/data/m2_5_counterfactual_transitions.npz", allow_pickle=False); lab = np.load(ROOT / "experiments/m2_sim/data/m2_8_absolute_readiness_labels.npz", allow_pickle=False)
    X = branch["next_states"].astype(np.float32); y = lab["success"].astype(np.float32); tr = lab["is_train"].astype(bool); assert len(X) == len(y) == 23040
    started = time.perf_counter(); rows = []; print(f"M2.10a frozen JEPA target-latent value heads | device={device} states={len(X)} train={int(tr.sum())} val={int((~tr).sum())} positives train/val={int(y[tr].sum())}/{int(y[~tr].sum())}", flush=True)
    for seed in args.seeds:
        jp_path = args.ckpt_dir / f"m2_5_counterfactual_state_jepa_seed{seed}.pt"; jp = torch.load(jp_path, map_location="cpu", weights_only=False); cfg = jp["config"]
        target = StateEncoder(23, latent_dim=cfg["latent_dim"], hidden=cfg["hidden"]).to(device); target.load_state_dict(jp["target_encoder"]); target.eval()
        for p in target.parameters(): p.requires_grad_(False)
        mean = jp["state_mean"].to("cpu").numpy(); std = jp["state_std"].to("cpu").numpy(); Xn = (X - mean) / std
        with torch.no_grad():
            z_all = target(torch.from_numpy(Xn).to(device)).cpu().numpy()
        ztr = torch.from_numpy(z_all[tr]); ytr = torch.from_numpy(y[tr]); zva = torch.from_numpy(z_all[~tr]); yva = y[~tr]; yv_t = torch.from_numpy(yva)
        torch.manual_seed(seed); np.random.seed(seed); model = JepaGoalValueNet(cfg["latent_dim"], 64).to(device); nparams = int(sum(p.numel() for p in model.parameters()))
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4); lossfn = nn.BCEWithLogitsLoss(); x_tr = ztr.to(device); y_tr = ytr.to(device); x_va = zva.to(device); y_va = yv_t.to(device)
        t0 = time.perf_counter(); hist = []
        for epoch in range(args.epochs):
            model.train(); perm = torch.randperm(len(x_tr), device=device); losses = []
            for i in range(0, len(x_tr), args.batch):
                idx = perm[i:i+args.batch]; logits = model(x_tr[idx]); loss = lossfn(logits, y_tr[idx]); opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach()))
            model.eval()
            with torch.no_grad(): va_logits = model(x_va).cpu().numpy(); va_loss = float(lossfn(torch.from_numpy(va_logits).to(device), y_va).item()); m = binary_metrics(va_logits, yva)
            rec = {"epoch": epoch+1, "train_loss": float(np.mean(losses)), "val_loss": va_loss, "val_acc": m["accuracy"], "val_auc": m["roc_auc"], "val_tpr": m["tpr_recall"], "val_tnr": m["tnr_specificity"]}; hist.append(rec)
            if epoch == 0 or (epoch+1) % 20 == 0 or epoch == args.epochs - 1: print(f"JEPAseed {seed} value epoch {epoch+1:02d}/{args.epochs}: train_loss={rec['train_loss']:.4f} val_loss={va_loss:.4f} val_acc={m['accuracy']:.4f} auc={m['roc_auc']:.4f} TPR={m['tpr_recall']:.4f} TNR={m['tnr_specificity']:.4f}", flush=True)
        model.eval(); elapsed = time.perf_counter() - t0
        with torch.no_grad(): va_logits = model(x_va).cpu().numpy()
        metrics = binary_metrics(va_logits, yva); ckpt = args.ckpt_dir / f"m2_10_jepa_value_seed{seed}.pt"
        torch.save({"state_dict": model.state_dict(), "config": {"latent_dim": cfg["latent_dim"], "hidden": 64}, "jepa_seed": seed, "jepa_checkpoint_sha256": hashlib.sha256(jp_path.read_bytes()).hexdigest()}, ckpt)
        rows.append({"seed": seed, "params": nparams, "epochs": args.epochs, "batch": args.batch, "train_seconds": elapsed, "val": metrics, "history": hist, "checkpoint": str(ckpt.relative_to(ROOT)).replace("\\", "/"), "checkpoint_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(), "jepa_checkpoint": str(jp_path.relative_to(ROOT)).replace("\\", "/"), "jepa_checkpoint_sha256": hashlib.sha256(jp_path.read_bytes()).hexdigest(), "frozen_target_encoder": True, "jepa_config": cfg})
        print(f"JEPAseed {seed} value final: acc={metrics['accuracy']:.4f} balanced={metrics['balanced_accuracy']:.4f} auc={metrics['roc_auc']:.4f} TPR={metrics['tpr_recall']:.4f} TNR={metrics['tnr_specificity']:.4f} params={nparams} train={elapsed:.2f}s", flush=True)
    def avg(k): return float(np.mean([r["val"][k] for r in rows]))
    payload = {"stage": "M2.10a", "protocol": "reports/M2_10_JEPA辅助候选规划方案.md", "scope": "value head trained on FROZEN M2.5 state-JEPA target latents; predicts M2.8 absolute lift-readiness label; new value model, JEPA encoder/target/predictor unchanged; not a policy/RL", "input": "16-d frozen JEPA target latent from real state23", "output": "lift-readiness logit/probability", "loss": "BCEWithLogitsLoss", "optimizer": "Adam lr1e-3 weight_decay1e-4", "seeds": args.seeds, "epochs": args.epochs, "batch_size": args.batch, "params": rows[0]["params"], "train_n": int(tr.sum()), "val_n": int((~tr).sum()), "val_positives": int(y[~tr].sum()), "jepa_weights_frozen": True, "results": rows, "mean_val_accuracy": avg("accuracy"), "mean_val_balanced_accuracy": avg("balanced_accuracy"), "mean_val_roc_auc": avg("roc_auc"), "mean_val_tpr_recall": avg("tpr_recall"), "mean_val_tnr_specificity": avg("tnr_specificity"), "wall_seconds_total": time.perf_counter() - started}
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out} | mean val acc={payload['mean_val_accuracy']:.4f} AUC={payload['mean_val_roc_auc']:.4f} TPR={payload['mean_val_tpr_recall']:.4f} TNR={payload['mean_val_tnr_specificity']:.4f} | wall={payload['wall_seconds_total']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
