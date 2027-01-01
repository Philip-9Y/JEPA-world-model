"""M2.7b: train LiftReadinessNet (MLP binary classifier) on real MuJoCo lift outcomes.

Input: 23-d state standardized on train. Target: can lift candidate achieve real
success within next <=3 lift decisions. This is supervised binary classification
with BCEWithLogitsLoss; validation is never used for gradients.

Optional --live-window opens a real-time Tk dashboard. The worker thread trains
and publishes each actual epoch's metrics through a thread-safe queue; the main
thread redraws the curves. The optional delay only slows the display, not the math.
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


class LiftReadinessNet(nn.Module):
    def __init__(self, in_dim: int = 23, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def binary_metrics(logits: np.ndarray, y: np.ndarray) -> dict:
    p = 1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40))); pred = p >= 0.5; yb = y.astype(bool)
    tp = int(np.sum(pred & yb)); tn = int(np.sum((~pred) & (~yb))); fp = int(np.sum(pred & (~yb))); fn = int(np.sum((~pred) & yb))
    npos = tp + fn; nneg = tn + fp
    precision = tp / (tp + fp) if tp + fp else 0.0; recall = tp / npos if npos else 0.0; tnr = tn / nneg if nneg else 0.0
    order = np.argsort(p); ranks = np.empty(len(p), dtype=np.float64); ranks[order] = np.arange(1, len(p) + 1)
    auc = (ranks[yb].sum() - npos * (npos + 1) / 2.0) / (npos * nneg) if npos and nneg else float("nan")
    return {"accuracy": (tp + tn) / len(y), "balanced_accuracy": 0.5 * (recall + tnr), "roc_auc": float(auc), "tpr_recall": recall, "tnr_specificity": tnr, "precision": precision, "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0, "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn}, "predicted_positive_rate": float(pred.mean()), "true_positive_rate": float(y.mean()), "mean_probability": float(p.mean())}


def _run_training(args, live=None) -> dict:
    torch.set_num_threads(4)
    branch = np.load(args.branches, allow_pickle=False); labels = np.load(args.labels, allow_pickle=False)
    X_all = branch["next_states"].astype(np.float32); y_all = labels["success"].astype(np.float32); trmask = labels["is_train"].astype(bool)
    assert X_all.shape == (23040, 23) and len(y_all) == 23040 and len(trmask) == 23040 and trmask.sum() == 17280
    mean = X_all[trmask].mean(0); std = X_all[trmask].std(0).clip(1e-3)
    Xn = (X_all - mean) / std
    Xtr = torch.from_numpy(Xn[trmask]); ytr = torch.from_numpy(y_all[trmask]); Xva = torch.from_numpy(Xn[~trmask]); yva = torch.from_numpy(y_all[~trmask])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} | train={len(Xtr)} positives={int(ytr.sum())} | val={len(Xva)} positives={int(yva.sum())} | MLP 23->{args.hidden}->{args.hidden}->1 SiLU BCE | epochs={args.epochs} batch={args.batch} seeds={args.seeds}", flush=True)
    started = time.perf_counter(); rows = []
    ckdir = args.checkpoint_dir if args.checkpoint_dir is not None else ROOT / "experiments/m2_sim/runs"
    ckdir.mkdir(parents=True, exist_ok=True)
    for seed_index, seed in enumerate(args.seeds):
        if live is not None:
            live.emit_seed(seed, seed_index, len(args.seeds))
        torch.manual_seed(seed); np.random.seed(seed)
        model = LiftReadinessNet(23, args.hidden).to(device); nparams = int(sum(p.numel() for p in model.parameters()))
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4); lossfn = nn.BCEWithLogitsLoss()
        x_tr = Xtr.to(device); y_tr = ytr.to(device); x_va = Xva.to(device); y_va = yva.to(device)
        t0 = time.perf_counter(); history = []
        for epoch in range(args.epochs):
            model.train(); perm = torch.randperm(len(x_tr), device=device); train_losses = []
            for i in range(0, len(x_tr), args.batch):
                idx = perm[i:i + args.batch]; logits = model(x_tr[idx]); loss = lossfn(logits, y_tr[idx])
                opt.zero_grad(); loss.backward(); opt.step(); train_losses.append(float(loss.detach()))
            model.eval()
            with torch.no_grad():
                va_logits = model(x_va).cpu().numpy(); va_loss = float(lossfn(torch.from_numpy(va_logits).to(device), y_va).item())
            vm = binary_metrics(va_logits, y_all[~trmask]); record = {"epoch": epoch + 1, "train_loss": float(np.mean(train_losses)), "val_loss": va_loss, "val_acc": vm["accuracy"], "val_auc": vm["roc_auc"], "val_positive_recall": vm["tpr_recall"], "val_tnr": vm["tnr_specificity"]}; history.append(record)
            if epoch == 0 or (epoch + 1) % 10 == 0 or epoch == args.epochs - 1:
                print(f"seed {seed} epoch {epoch+1:02d}/{args.epochs}: train_loss={record['train_loss']:.4f} val_loss={va_loss:.4f} val_acc={vm['accuracy']:.4f} auc={vm['roc_auc']:.4f} recall={vm['tpr_recall']:.4f}", flush=True)
            if live is not None:
                live.emit_epoch(record)
                if args.epoch_delay > 0:
                    time.sleep(args.epoch_delay)
        train_sec = time.perf_counter() - t0; model.eval()
        with torch.no_grad(): va_logits = model(x_va).cpu().numpy()
        metrics = binary_metrics(va_logits, y_all[~trmask])
        ckpt = ckdir / f"m2_7_lift_readiness_seed{seed}.pt"
        torch.save({"state_dict": model.state_dict(), "state_mean": torch.from_numpy(mean), "state_std": torch.from_numpy(std), "config": {"in_dim": 23, "hidden": args.hidden}, "seed": seed}, ckpt)
        try:
            ckpt_display = str(ckpt.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
        except ValueError:
            ckpt_display = str(ckpt.resolve())
        row = {"seed": seed, "params": nparams, "epochs": args.epochs, "batch": args.batch, "hidden": args.hidden, "train_seconds": train_sec, "val": metrics, "history": history, "checkpoint": ckpt_display, "checkpoint_bytes": ckpt.stat().st_size, "checkpoint_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest()}
        rows.append(row)
        print(f"seed {seed} final: acc={metrics['accuracy']:.4f} balanced_acc={metrics['balanced_accuracy']:.4f} auc={metrics['roc_auc']:.4f} TPR={metrics['tpr_recall']:.4f} TNR={metrics['tnr_specificity']:.4f} precision={metrics['precision']:.4f} f1={metrics['f1']:.4f} confusion={metrics['confusion']} params={nparams} train={train_sec:.2f}s", flush=True)
    def avg(key): return float(np.mean([r["val"][key] for r in rows]))
    payload = {"stage": "M2.7b", "protocol": "reports/M2_7_学习可抬起价值就绪模型方案.md", "scope": "supervised lift-readiness binary classifier on real MuJoCo branch states; short-horizon value, not general planner", "model": "LiftReadinessNet MLP 23->hidden->hidden->1 SiLU logits", "seeds": args.seeds, "epochs": args.epochs, "batch_size": args.batch, "optimizer": f"Adam lr={args.lr:g} weight_decay=1e-4", "loss": "BCEWithLogitsLoss", "params": rows[0]["params"], "train_n": int(trmask.sum()), "val_n": int((~trmask).sum()), "val_class_threshold": 0.5, "results": rows,
               "mean_val_accuracy": avg("accuracy"), "mean_val_balanced_accuracy": avg("balanced_accuracy"), "mean_val_roc_auc": avg("roc_auc"), "mean_val_tpr_recall": avg("tpr_recall"), "mean_val_tnr_specificity": avg("tnr_specificity"), "mean_val_precision": avg("precision"), "mean_val_f1": avg("f1"), "wall_seconds_total": time.perf_counter() - started}
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out} | mean acc={payload['mean_val_accuracy']:.4f} balanced={payload['mean_val_balanced_accuracy']:.4f} auc={payload['mean_val_roc_auc']:.4f} TPR={payload['mean_val_tpr_recall']:.4f} TNR={payload['mean_val_tnr_specificity']:.4f} | wall={payload['wall_seconds_total']:.1f}s", flush=True)
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description="Train M2.7 LiftReadinessNet")
    ap.add_argument("--branches", type=Path, default=ROOT / "experiments/m2_sim/data/m2_5_counterfactual_transitions.npz")
    ap.add_argument("--labels", type=Path, default=ROOT / "experiments/m2_sim/data/m2_7_lift_readiness_labels.npz")
    ap.add_argument("--out", type=Path, default=REPORTS_DIR / "m2_7_readiness_results.json")
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--batch", type=int, default=256); ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--checkpoint-dir", type=Path, default=None, help="default: experiments/m2_sim/runs (official checkpoints)")
    ap.add_argument("--live-window", action="store_true", help="show real-time Tk training dashboard (actual epoch metrics)")
    ap.add_argument("--linger-seconds", type=float, default=8.0, help="seconds to keep the live window after training (ignored without --live-window)")
    ap.add_argument("--epoch-delay", type=float, default=0.0, help="optional display pacing seconds per epoch; math unchanged")
    args = ap.parse_args()
    if args.live_window:
        from .live_mlp_training_window import LiveMLPTrainingWindow
        win = LiveMLPTrainingWindow(total_epochs=args.epochs, seeds=args.seeds, hidden=args.hidden, batch=args.batch, learning_rate=args.lr)

        def work(window):
            payload = _run_training(args, live=window)
            window.emit_done({"mean_val_accuracy": payload["mean_val_accuracy"], "mean_val_roc_auc": payload["mean_val_roc_auc"]})

        win.run_with(work, linger_seconds=args.linger_seconds)
        return 0
    _run_training(args, live=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
