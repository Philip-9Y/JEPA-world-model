"""M2.4: clocked behavior-cloning skill policy from M2.2a state demonstrations.

The policy sees the 23-d simulator state plus a normalized decision clock t/90
and predicts one of four skills: hover / descend / close / lift. The clock is
needed because the scripted demonstrator's hover->descend switch happens after
a fixed number of steps even though the state looks stationary. This is a
learned policy baseline, NOT the JEPA world model and NOT a fully reactive policy.

With --live-window, a real MuJoCo viewer replays an actual training trajectory
while training runs and overlays epoch/loss. The replay is labelled as data,
not as model-controlled simulation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .live_training_window import TrainingLiveWindow
from .reach_baseline import REPORTS_DIR, ROOT


CLASS_NAMES = ("hover", "descend", "close", "lift")
PHASE_TO_CLASS = {"approach": 0, "descend": 1, "close": 2, "lift": 3, "hold": 3}


class ClockedSkillPolicy(nn.Module):
    def __init__(self, input_dim: int = 24, hidden: int = 128, classes: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_dataset(raw) -> dict:
    obs = raw["obs"].astype(np.float32)
    seeds = raw["seeds"]
    phases = raw["phases"]
    meta = json.loads((REPORTS_DIR / "m2_2_dataset.json").read_text(encoding="utf-8"))
    train_seeds = set(meta["train_seeds"])
    train_ep = np.array([int(s) in train_seeds for s in seeds])
    n_ep, n_trans = obs.shape[0], obs.shape[1] - 1
    assert len(phases) == n_trans + 1
    labels = np.tile(np.array([PHASE_TO_CLASS[str(p)] for p in phases[:-1]], dtype=np.int64), n_ep)
    clock = np.tile(np.arange(n_trans, dtype=np.float32) / float(n_trans), n_ep)
    states = obs[:, :-1].reshape(-1, obs.shape[-1])
    x = np.concatenate([states, clock[:, None]], axis=1).astype(np.float32)
    episode_mask = np.repeat(train_ep, n_trans)
    return {"X": torch.from_numpy(x), "y": torch.from_numpy(labels), "train_mask": torch.from_numpy(episode_mask),
            "episodes": int(n_ep), "transitions": int(len(x)), "train_transitions": int(episode_mask.sum()), "val_transitions": int((~episode_mask).sum())}


def class_confusion(y_true: np.ndarray, y_pred: np.ndarray) -> list[list[int]]:
    cm = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm.tolist()


def main() -> int:
    parser = argparse.ArgumentParser(description="M2.4 clocked behavior-cloning skill policy")
    parser.add_argument("--raw", type=Path, default=ROOT / "experiments/m2_sim/data/m2_2_trajectories.npz")
    parser.add_argument("--json", type=Path, default=REPORTS_DIR / "m2_4_skill_policy_results.json")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--live-window", action="store_true", help="Open real MuJoCo viewer replaying a real training trajectory while training")
    parser.add_argument("--replay-seed", type=int, default=1000)
    parser.add_argument("--linger-seconds", type=float, default=10.0, help="Keep live window after training for this many seconds; 0=until closed")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    raw = np.load(args.raw, allow_pickle=False)
    ds = build_dataset(raw)
    tr, va = ds["train_mask"], ~ds["train_mask"]
    tx, ty = ds["X"][tr], ds["y"][tr]
    vx, vy = ds["X"][va], ds["y"][va]
    mean = tx.mean(0); std = tx.std(0).clamp_min(1e-3)
    tx_n = (tx - mean) / std; vx_n = (vx - mean) / std
    print(f"device=cpu | M2.4 clocked skill policy | epochs={args.epochs} batch=256 hidden={args.hidden} seeds={args.seeds} | train={len(tx)} val={len(vx)}", flush=True)
    live = None
    if args.live_window:
        live = TrainingLiveWindow(raw, replay_seed=args.replay_seed, linger_seconds=args.linger_seconds, title="M2.4 skill policy training live")
        live.start()
    started = time.perf_counter()
    rows = []
    try:
        for seed in args.seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = ClockedSkillPolicy(input_dim=24, hidden=args.hidden, classes=4)
            opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
            history = []
            seed_started = time.perf_counter()
            for epoch in range(args.epochs):
                model.train()
                perm = torch.randperm(len(tx_n))
                losses = []
                for i in range(0, len(tx_n), 256):
                    idx = perm[i:i + 256]
                    loss = F.cross_entropy(model(tx_n[idx]), ty[idx])
                    opt.zero_grad(); loss.backward(); opt.step()
                    losses.append(float(loss.detach()))
                model.eval()
                with torch.no_grad():
                    logits = model(vx_n)
                    val_loss = float(F.cross_entropy(logits, vy).item())
                    val_acc = float((logits.argmax(1) == vy).float().mean().item())
                history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "val_loss": val_loss, "val_acc": val_acc})
                if live is not None:
                    live.update(epoch=epoch + 1, total_epochs=args.epochs, loss=float(np.mean(losses)), val_acc=val_acc, model_seed=seed)
                if epoch == 0 or (epoch + 1) % 40 == 0 or epoch == args.epochs - 1:
                    print(f"seed {seed} epoch {epoch+1}/{args.epochs}: train_loss={np.mean(losses):.4f} val_loss={val_loss:.4f} val_acc={val_acc*100:.2f}%", flush=True)
            model.eval()
            with torch.no_grad():
                pred = model(vx_n).argmax(1)
                acc = float((pred == vy).float().mean().item())
                cm = class_confusion(vy.numpy(), pred.numpy())
                per_class = {name: {"correct": int(cm[i][i]), "total": int(sum(cm[i])), "accuracy": float(cm[i][i] / max(1, sum(cm[i])))} for i, name in enumerate(CLASS_NAMES)}
            ckdir = ROOT / "experiments/m2_sim/runs"; ckdir.mkdir(parents=True, exist_ok=True)
            ckpt = ckdir / f"m2_4_clock_skill_policy_seed{seed}.pt"
            torch.save({"model": model.state_dict(), "input_mean": mean, "input_std": std, "config": {"input_dim": 24, "state_dim": 23, "clock": "decision_index / 90", "hidden": args.hidden, "classes": 4, "class_names": list(CLASS_NAMES), "phase_to_class": PHASE_TO_CLASS}, "seed": seed, "epochs": args.epochs}, ckpt)
            row = {"seed": seed, "epochs": args.epochs, "hidden": args.hidden, "params": int(sum(p.numel() for p in model.parameters())), "trainable_params": int(sum(p.numel() for p in model.parameters())), "val_accuracy": acc, "final_val_loss": history[-1]["val_loss"], "per_class": per_class, "confusion_matrix": cm, "checkpoint": str(ckpt.relative_to(ROOT)).replace("\\", "/"), "checkpoint_bytes": ckpt.stat().st_size, "checkpoint_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(), "train_seconds": time.perf_counter() - seed_started}
            rows.append(row); print(f"seed {seed}: val_acc={acc*100:.2f}% final_val_loss={history[-1]['val_loss']:.4f} params={row['params']} time={row['train_seconds']:.2f}s", flush=True)
        training_seconds_total = time.perf_counter() - started
    finally:
        if live is not None:
            live.finish_training()
            live.wait_closed(timeout=(args.linger_seconds + 2.0) if args.linger_seconds > 0 else None)
            print("[live-window] wait done", flush=True)
    total_process_seconds = time.perf_counter() - started
    payload = {
        "stage": "M2.4", "scope": "clocked behavior-cloning skill policy baseline (NOT JEPA world model; NOT from pixels)",
        "data": str(args.raw.relative_to(ROOT)).replace("\\", "/"), "config": {"epochs": args.epochs, "batch_size": 256, "hidden": args.hidden, "optimizer": "Adam", "lr": 1e-3, "weight_decay": 1e-4, "loss": "cross entropy", "input": ["state(qpos+qvel,23) standardized on train", "decision clock t/90 standardized on train"], "classes": list(CLASS_NAMES), "phase_label_map": PHASE_TO_CLASS, "train_transitions": ds["train_transitions"], "val_transitions": ds["val_transitions"], "device": "cpu"},
        "seeds": args.seeds, "results": rows,
        "mean_val_accuracy": float(np.mean([r["val_accuracy"] for r in rows])),
        "training_wall_seconds_total": training_seconds_total,
        "total_process_seconds_with_linger": total_process_seconds,
        "live_window": {"used": bool(args.live_window), "replay_seed": args.replay_seed if args.live_window else None, "linger_seconds": args.linger_seconds if args.live_window else None, "note": "viewer replays a real saved training trajectory; arm motion is NOT model-controlled during gradient descent"},
        "note": "Exploratory follow-up after M2.3. Clock feature is essential for time-based demonstrator phase switches. Policy success must be tested in actual MuJoCo closed loop; high val accuracy alone is not control success.",
    }
    args.json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.json} | mean val_acc={payload['mean_val_accuracy']*100:.2f}% | training_wall={payload['training_wall_seconds_total']:.1f}s | process_with_linger={payload['total_process_seconds_with_linger']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
