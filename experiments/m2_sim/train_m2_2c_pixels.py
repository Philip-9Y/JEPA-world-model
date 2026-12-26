"""M2.2c: first pixel-encoder JEPA baseline on the stored 64x64 RGB trajectories.

Same transition split as M2.2b (48 train seeds / 16 val seeds), same 5-D actions,
same action-conditioned latent prediction target. Only the observation changes:
64x64 RGB pixels -> small CNN encoder -> 16-D unit-sphere latent, instead of qpos/qvel.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.m1_toy.models import normalized_mse, variance_regularizer
from .reach_baseline import REPORTS_DIR, ROOT
from .train_m2_2 import ActionStatePredictor, _train_ignore_predictor


class PixelEncoder(nn.Module):
    def __init__(self, latent_dim: int = 16, hidden: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=4, stride=2, padding=1), nn.GroupNorm(4, 16), nn.SiLU(),
            nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=1), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1), nn.GroupNorm(4, 48), nn.SiLU(),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(48 * 8 * 8, hidden), nn.SiLU(), nn.Linear(hidden, latent_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] == 3:  # batches are loaded as NHWC uint8-derived images
            x = x.permute(0, 3, 1, 2).contiguous()
        return F.normalize(self.head(self.conv(x)), dim=-1)


def _images_uint8(ds, key="images"):
    arr = np.ascontiguousarray(ds[key])
    # shape (episodes, transitions, 64,64,3) -> flatten episodes/transitions
    return torch.from_numpy(arr.reshape((-1,) + arr.shape[2:]))


def _norm_images(x: torch.Tensor, device: torch.device) -> torch.Tensor:
    return x.to(device, non_blocking=True).float().div_(255.0).sub_(0.5).div_(0.5)


def run_seed(seed: int, ds, train_mask: np.ndarray, epochs: int = 20, batch: int = 128, latent_dim: int = 16) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_t = _images_uint8(ds, "images")
    img_next_t = _images_uint8(ds, "images_next")
    act_all = torch.from_numpy(np.asarray(ds["actions"], dtype=np.float32).reshape(-1, 5))
    a_mean = act_all[train_mask].mean(0)
    a_std = act_all[train_mask].std(0).clip(1e-3)
    acts = ((act_all - a_mean) / a_std).to(device)
    train_idx = torch.from_numpy(np.nonzero(train_mask)[0].astype(np.int64))
    val_idx = torch.from_numpy(np.nonzero(~train_mask)[0].astype(np.int64))
    train_idx_gpu = train_idx.to(device)
    val_idx_gpu = val_idx.to(device)
    encoder = PixelEncoder(latent_dim=latent_dim).to(device)
    target_encoder = copy.deepcopy(encoder).to(device)
    for p in target_encoder.parameters():
        p.requires_grad_(False)
    predictor = ActionStatePredictor(latent_dim=latent_dim, action_dim=5, hidden=64).to(device)
    optimizer = torch.optim.Adam(list(encoder.parameters()) + list(predictor.parameters()), lr=1e-3, weight_decay=1e-4)
    started = time.perf_counter()
    history = []
    for epoch in range(epochs):
        encoder.train(); predictor.train()
        perm = train_idx_gpu[torch.randperm(len(train_idx_gpu), device=device)]
        ep_losses = []
        for i in range(0, len(perm), batch):
            idx = perm[i : i + batch]
            xb = img_t[idx.cpu()].to(device).float().div_(255.0).sub_(0.5).div_(0.5)
            xnb = img_next_t[idx.cpu()].to(device).float().div_(255.0).sub_(0.5).div_(0.5)
            z = encoder(xb)
            with torch.no_grad():
                target_z = target_encoder(xnb)
            pred_z = predictor(z, acts[idx])
            loss = normalized_mse(pred_z, target_z) + 0.1 * variance_regularizer(z)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            with torch.no_grad():
                for tp, op in zip(target_encoder.parameters(), encoder.parameters()):
                    tp.data.mul_(0.99).add_(op.data, alpha=0.01)
            ep_losses.append(float(loss.detach()))
        history.append(float(np.mean(ep_losses)))
        if epoch == 0 or epoch == epochs - 1 or (epoch + 1) % 5 == 0:
            print(f"seed {seed} epoch {epoch+1}/{epochs}: train_loss={history[-1]:.5f}", flush=True)
    train_seconds = time.perf_counter() - started
    encoder.eval(); predictor.eval(); target_encoder.eval()
    def encode_batches(enc, indices, bs=256):
        outs = []
        with torch.no_grad():
            for i in range(0, len(indices), bs):
                idx = indices[i : i + bs].cpu()
                xb = img_t[idx].to(device).float().div_(255.0).sub_(0.5).div_(0.5)
                outs.append(enc(xb))
        return torch.cat(outs, 0)
    z_t_va = encode_batches(encoder, val_idx)
    with torch.no_grad():
        outs = []
        for i in range(0, len(val_idx), 256):
            idx = val_idx[i : i + 256]
            xnb = img_next_t[idx].to(device).float().div_(255.0).sub_(0.5).div_(0.5)
            outs.append(target_encoder(xnb))
        z_next_va = torch.cat(outs, 0)
        z_cur_target_va = encode_batches(target_encoder, val_idx)
        pred_z_va = predictor(z_t_va, acts[val_idx_gpu])
        action_nmse = float((pred_z_va - z_next_va).pow(2).mean().item())
        persist_nmse = float((z_cur_target_va - z_next_va).pow(2).mean().item())
        persist_online_nmse = float((z_t_va - z_next_va).pow(2).mean().item())
    # frozen-target ignore-action baseline (same target latents, same predictor architecture)
    z_tr_target = encode_batches(target_encoder, train_idx)
    z_next_tr = []
    with torch.no_grad():
        for i in range(0, len(train_idx), 256):
            idx = train_idx[i : i + 256]
            xnb = img_next_t[idx].to(device).float().div_(255.0).sub_(0.5).div_(0.5)
            z_next_tr.append(target_encoder(xnb))
        z_next_tr = torch.cat(z_next_tr, 0)
    ignore_model = _train_ignore_predictor(target_encoder, z_tr_target, z_next_tr, epochs=epochs, seed=seed, latent_dim=latent_dim, hidden=64).to(device)
    ignore_model.eval()
    with torch.no_grad():
        zeros = torch.zeros((len(z_cur_target_va), 0), dtype=z_cur_target_va.dtype, device=device)
        ignore_pred = ignore_model(z_cur_target_va, zeros)
        ignore_nmse = float((ignore_pred - z_next_va).pow(2).mean().item())
    online_std = float(z_t_va.std(dim=0, unbiased=False).mean().item())
    target_std = float(z_next_va.std(dim=0, unbiased=False).mean().item())
    # per-phase errors
    phase_for_flat = np.tile(np.asarray(ds["phases"])[:-1], len(ds["seeds"]))
    val_phases = phase_for_flat[~train_mask]
    per_phase = {}
    for ph in ("approach", "descend", "close", "lift", "hold"):
        m = val_phases == ph
        if m.any():
            per_phase[ph] = float((pred_z_va[torch.from_numpy(m).to(device)] - z_next_va[torch.from_numpy(m).to(device)]).pow(2).mean().item())
    ckpt_dir = ROOT / "experiments" / "m2_sim" / "runs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"m2_2c_pixel_jepa_seed{seed}.pt"
    torch.save(
        {"encoder": encoder.state_dict(), "target_encoder": target_encoder.state_dict(), "predictor": predictor.state_dict(),
         "action_mean": a_mean.cpu(), "action_std": a_std.cpu(), "config": {"latent_dim": latent_dim, "image_size": 64, "channels": 3}, "seed": seed},
        ckpt_path,
    )
    return {
        "seed": seed,
        "epochs": epochs,
        "trainable_params": int(sum(p.numel() for p in encoder.parameters()) + sum(p.numel() for p in predictor.parameters())),
        "action_nmse": action_nmse,
        "persistence_target_nmse": persist_nmse,
        "persistence_online_nmse": persist_online_nmse,
        "ignore_action_nmse": ignore_nmse,
        "action_vs_persistence_ratio": action_nmse / persist_nmse if persist_nmse else None,
        "action_vs_ignore_ratio": action_nmse / ignore_nmse if ignore_nmse else None,
        "per_phase_action_nmse": per_phase,
        "online_latent_std": online_std,
        "target_latent_std": target_std,
        "first_train_loss": history[0],
        "last_train_loss": history[-1],
        "train_seconds": train_seconds,
        "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        "checkpoint": str(ckpt_path.relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_bytes": ckpt_path.stat().st_size,
        "checkpoint_sha256": hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="M2.2c pixel-encoder JEPA baseline on 64x64 RGB trajectories")
    parser.add_argument("--data", type=Path, default=ROOT / "experiments" / "m2_sim" / "data" / "m2_2_trajectories.npz")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--json", type=Path, default=REPORTS_DIR / "m2_2c_pixel_results.json")
    args = parser.parse_args()
    torch.set_num_threads(4)
    raw = np.load(args.data, allow_pickle=False)
    ds = {"images": np.ascontiguousarray(raw["images"][:, :-1]), "actions": raw["actions"], "phases": raw["phases"], "seeds": raw["seeds"]}
    # next-frame images for each transition are obs[:,1:]; make contiguous array view
    ds["images_next"] = np.ascontiguousarray(raw["images"][:, 1:])
    summary = json.loads((REPORTS_DIR / "m2_2_dataset.json").read_text(encoding="utf-8"))
    train_seeds = set(summary["train_seeds"])
    ep_train = np.array([int(s) in train_seeds for s in ds["seeds"]])
    train_mask = np.repeat(ep_train, ds["actions"].shape[1])
    print(f"device={'cuda' if torch.cuda.is_available() else 'cpu'} | train_transitions={train_mask.sum()} val_transitions={(~train_mask).sum()} | image_shape={ds['images'].shape[1:]}", flush=True)
    started = time.perf_counter()
    rows = []
    for seed in args.seeds:
        row = run_seed(seed, ds, train_mask, epochs=args.epochs)
        rows.append(row)
        print(f"seed {seed}: action={row['action_nmse']:.6f} | persistence={row['persistence_target_nmse']:.6f} | ignore={row['ignore_action_nmse']:.6f} | std={row['online_latent_std']:.4f} | train={row['train_seconds']:.1f}s")
    payload = {
        "stage": "M2.2c",
        "scope": "64x64 RGB pixel-encoder JEPA baseline; same action-conditioned latent target as M2.2b; no planner/control",
        "data_summary": str(args.data.relative_to(ROOT)).replace("\\", "/"),
        "data": {"train_transitions": int(train_mask.sum()), "val_transitions": int((~train_mask).sum()), "image_shape": list(ds["images"].shape[1:])},
        "config": {"epochs": args.epochs, "batch_size": 128, "learning_rate": 1e-3, "ema_target": 0.99, "latent_dim": 16, "image_size": 64, "encoder": "3 conv + groupnorm + SiLU + MLP head", "predictor_hidden": 64, "loss": "normalized latent MSE + 0.1 variance regularizer", "device": "cuda" if torch.cuda.is_available() else "cpu"},
        "seeds": args.seeds,
        "results": rows,
        "mean_action_nmse": float(np.mean([r["action_nmse"] for r in rows])),
        "mean_persistence_target_nmse": float(np.mean([r["persistence_target_nmse"] for r in rows])),
        "mean_ignore_action_nmse": float(np.mean([r["ignore_action_nmse"] for r in rows])),
        "all_action_better_than_persistence": all(r["action_nmse"] < r["persistence_target_nmse"] for r in rows),
        "all_action_better_than_ignore": all(r["action_nmse"] < r["ignore_action_nmse"] for r in rows),
        "wall_seconds_total": time.perf_counter() - started,
        "note": "Exploratory pixel baseline on scripted-teacher trajectories. Different input from M2.2b state baseline (reported separately, not the same latent space). Checkpoints local only.",
    }
    args.json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.json} | total wall={payload['wall_seconds_total']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
