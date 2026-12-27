"""M2.2e: physically-grounded pixel JEPA using auxiliary qpos readout heads.

The only change vs M2.2c is training-time supervision:
  * readout_current: online z_t -> current qpos[8 selected physical values]
  * readout_next: predicted z_hat_{t+1} -> next qpos[8 selected values]
Auxiliary losses are added to the JEPA latent-prediction loss with fixed lambda=1.
The readout heads are discarded at inference; RGB + action are still the only
model inputs. Plan: reports/M2_2e_实验方案.md (written before training).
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

from experiments.m1_toy.models import normalized_mse, variance_regularizer
from .reach_baseline import REPORTS_DIR, ROOT
from .train_m2_2 import ActionStatePredictor, _train_ignore_predictor
from .train_m2_2c_pixels import PixelEncoder


TARGET_INDICES = [0, 1, 2, 7, 8, 9, 10, 11]
AUX_LAMBDA = 1.0


def _norm_imgs(x: torch.Tensor, device) -> torch.Tensor:
    return x.to(device).float().div_(255.0).sub_(0.5).div_(0.5)


def run_seed(seed: int, ds: dict, train_mask: np.ndarray, epochs: int = 20, batch: int = 128, aux_lambda: float = AUX_LAMBDA, ckpt_prefix: str = "m2_2e_grounded_pixel", aux_scope: str = "both", predictor_hidden: int = 64, predictor_layers: int = 1) -> dict:
    if aux_scope not in ("both", "current"):
        raise ValueError("aux_scope must be 'both' or 'current'")
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_t, img_next_t = ds["img_t"], ds["img_next_t"]
    acts_all = torch.from_numpy(np.asarray(ds["actions"], dtype=np.float32).reshape(-1, 5))
    a_mean = acts_all[train_mask].mean(0)
    a_std = acts_all[train_mask].std(0).clip(1e-3)
    acts = ((acts_all - a_mean) / a_std).to(device)
    y_t_np = ds["qpos_t"][:, TARGET_INDICES].astype(np.float32)
    y_next_np = ds["qpos_next"][:, TARGET_INDICES].astype(np.float32)
    y_mean_np = y_t_np[train_mask].mean(0)
    y_std_np = y_t_np[train_mask].std(0).clip(1e-4)
    y_t = torch.from_numpy((y_t_np - y_mean_np) / y_std_np).to(device)
    y_next = torch.from_numpy((y_next_np - y_mean_np) / y_std_np).to(device)
    train_idx = torch.from_numpy(np.nonzero(train_mask)[0].astype(np.int64)).to(device)
    val_idx = torch.from_numpy(np.nonzero(~train_mask)[0].astype(np.int64)).to(device)
    encoder = PixelEncoder(latent_dim=16).to(device)
    target_encoder = copy.deepcopy(encoder).to(device)
    for p in target_encoder.parameters():
        p.requires_grad_(False)
    predictor = ActionStatePredictor(latent_dim=16, action_dim=5, hidden=predictor_hidden, num_hidden_layers=predictor_layers).to(device)
    readout_current = nn.Linear(16, len(TARGET_INDICES)).to(device)
    readout_next = nn.Linear(16, len(TARGET_INDICES)).to(device) if aux_scope == "both" else None
    params = list(encoder.parameters()) + list(predictor.parameters()) + list(readout_current.parameters())
    if readout_next is not None:
        params += list(readout_next.parameters())
    optimizer = torch.optim.Adam(params, lr=1e-3, weight_decay=1e-4)
    started = time.perf_counter()
    history = []
    for epoch in range(epochs):
        encoder.train(); predictor.train(); readout_current.train()
        if readout_next is not None:
            readout_next.train()
        perm = train_idx[torch.randperm(len(train_idx), device=device)]
        ep_jepa, ep_auxc, ep_auxn = [], [], []
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            idx_cpu = idx.cpu()
            xb = _norm_imgs(img_t[idx_cpu], device)
            xnb = _norm_imgs(img_next_t[idx_cpu], device)
            z = encoder(xb)
            with torch.no_grad():
                target_z = target_encoder(xnb)
            pred_z = predictor(z, acts[idx])
            jepa_loss = normalized_mse(pred_z, target_z)
            aux_c = torch.nn.functional.mse_loss(readout_current(z), y_t[idx])
            if readout_next is not None:
                aux_n = torch.nn.functional.mse_loss(readout_next(pred_z), y_next[idx])
                loss = jepa_loss + 0.1 * variance_regularizer(z) + aux_lambda * (aux_c + aux_n)
            else:
                aux_n = torch.zeros((), device=device)
                loss = jepa_loss + 0.1 * variance_regularizer(z) + aux_lambda * aux_c
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            with torch.no_grad():
                for tp, op in zip(target_encoder.parameters(), encoder.parameters()):
                    tp.data.mul_(0.99).add_(op.data, alpha=0.01)
            ep_jepa.append(float(jepa_loss.detach())); ep_auxc.append(float(aux_c.detach())); ep_auxn.append(float(aux_n.detach()))
        history.append({"epoch": epoch + 1, "jepa": float(np.mean(ep_jepa)), "aux_current": float(np.mean(ep_auxc)), "aux_next": float(np.mean(ep_auxn))})
        if epoch == 0 or epoch == epochs - 1 or (epoch + 1) % 5 == 0:
            print(f"seed {seed} epoch {epoch+1}/{epochs}: jepa={history[-1]['jepa']:.5f} aux_cur={history[-1]['aux_current']:.5f} aux_next={history[-1]['aux_next']:.5f}", flush=True)
    train_seconds = time.perf_counter() - started
    encoder.eval(); predictor.eval(); target_encoder.eval()
    def enc_target(indices, source, bs=256):
        outs = []
        with torch.no_grad():
            for i in range(0, len(indices), bs):
                idx = indices[i:i + bs].cpu()
                x = _norm_imgs(source[idx], device)
                outs.append(target_encoder(x))
        return torch.cat(outs, 0)
    with torch.no_grad():
        z_t_va = []
        for i in range(0, len(val_idx), 256):
            idx = val_idx[i:i + 256].cpu()
            z_t_va.append(encoder(_norm_imgs(img_t[idx], device)))
        z_t_va = torch.cat(z_t_va, 0)
        z_next_va = enc_target(val_idx, img_next_t)
        z_persist_va = enc_target(val_idx, img_t)
        pred_va = predictor(z_t_va, acts[val_idx])
        action_nmse = float((pred_va - z_next_va).pow(2).mean().item())
        persist_nmse = float((z_persist_va - z_next_va).pow(2).mean().item())
        online_std = float(z_t_va.std(0, unbiased=False).mean().item())
        target_std = float(z_next_va.std(0, unbiased=False).mean().item())
    z_tr_target = enc_target(train_idx, img_t)
    z_next_tr = enc_target(train_idx, img_next_t)
    ignore_model = _train_ignore_predictor(target_encoder, z_tr_target, z_next_tr, epochs=epochs, seed=seed, latent_dim=16, hidden=predictor_hidden, num_hidden_layers=predictor_layers).to(device)
    ignore_model.eval()
    with torch.no_grad():
        zeros = torch.zeros((len(z_persist_va), 0), dtype=z_persist_va.dtype, device=device)
        ignore_nmse = float((ignore_model(z_persist_va, zeros) - z_next_va).pow(2).mean().item())
    ckpt_dir = ROOT / "experiments/m2_sim/runs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{ckpt_prefix}_seed{seed}.pt"
    torch.save(
        {"encoder": encoder.state_dict(), "target_encoder": target_encoder.state_dict(), "predictor": predictor.state_dict(),
         "action_mean": a_mean.cpu(), "action_std": a_std.cpu(),
        "config": {"latent_dim": 16, "image_size": 64, "channels": 3, "aux_lambda": aux_lambda, "aux_scope": aux_scope, "target_indices": TARGET_INDICES},
        "predictor_config": {"hidden": predictor_hidden, "num_hidden_layers": predictor_layers},
         "y_mean": y_mean_np, "y_std": y_std_np, "seed": seed},
        ckpt_path,
    )
    return {
        "seed": seed, "epochs": epochs, "aux_lambda": aux_lambda, "aux_scope": aux_scope, "predictor_hidden": predictor_hidden, "predictor_layers": predictor_layers,
        "checkpoint": str(ckpt_path.relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_bytes": ckpt_path.stat().st_size,
        "checkpoint_sha256": hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
        "trainable_params_main": int(sum(p.numel() for p in encoder.parameters()) + sum(p.numel() for p in predictor.parameters())),
        "trainable_params_with_aux_heads": int(sum(p.numel() for p in params)),
        "action_nmse": action_nmse,
        "persistence_target_nmse": persist_nmse,
        "ignore_action_nmse": ignore_nmse,
        "action_vs_persistence_ratio": action_nmse / persist_nmse if persist_nmse else None,
        "action_vs_ignore_ratio": action_nmse / ignore_nmse if ignore_nmse else None,
        "online_latent_std": online_std, "target_latent_std": target_std,
        "history": history,
        "last_train": history[-1],
        "train_seconds": train_seconds,
        "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        "checkpoint_target_indices": TARGET_INDICES,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="M2.2e physically grounded pixel JEPA with auxiliary qpos readouts")
    parser.add_argument("--data", type=Path, default=ROOT / "experiments/m2_sim/data/m2_2_trajectories.npz")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--aux-lambda", type=float, default=AUX_LAMBDA)
    parser.add_argument("--aux-scope", choices=("both", "current"), default="both")
    parser.add_argument("--predictor-hidden", type=int, default=64)
    parser.add_argument("--predictor-layers", type=int, default=1)
    parser.add_argument("--ckpt-prefix", default="m2_2e_grounded_pixel")
    parser.add_argument("--json", type=Path, default=REPORTS_DIR / "m2_2e_grounded_results.json")
    args = parser.parse_args()
    torch.set_num_threads(4)
    raw = np.load(args.data, allow_pickle=False)
    images = raw["images"]
    obs = raw["obs"]
    summary = json.loads((REPORTS_DIR / "m2_2_dataset.json").read_text(encoding="utf-8"))
    train_seeds = set(summary["train_seeds"])
    ep_train = np.array([int(s) in train_seeds for s in raw["seeds"]])
    train_mask = np.repeat(ep_train, images.shape[1] - 1)
    ds = {
        "img_t": torch.from_numpy(np.ascontiguousarray(images[:, :-1]).reshape(-1, 64, 64, 3)),
        "img_next_t": torch.from_numpy(np.ascontiguousarray(images[:, 1:]).reshape(-1, 64, 64, 3)),
        "actions": raw["actions"],
        "qpos_t": obs[:, :-1, :12].reshape(-1, 12),
        "qpos_next": obs[:, 1:, :12].reshape(-1, 12),
    }
    print(f"device={'cuda' if torch.cuda.is_available() else 'cpu'} | train={train_mask.sum()} val={(~train_mask).sum()} | auxλ={AUX_LAMBDA} | targets={TARGET_INDICES}", flush=True)
    started = time.perf_counter()
    rows = []
    for seed in args.seeds:
        row = run_seed(seed, ds, train_mask, epochs=args.epochs, aux_lambda=args.aux_lambda, ckpt_prefix=args.ckpt_prefix, aux_scope=args.aux_scope, predictor_hidden=args.predictor_hidden, predictor_layers=args.predictor_layers)
        rows.append(row)
        print(f"seed {seed}: action={row['action_nmse']:.6f} | persistence={row['persistence_target_nmse']:.6f} | ignore={row['ignore_action_nmse']:.6f} | std={row['online_latent_std']:.3f} | train={row['train_seconds']:.1f}s | last_jepa={row['last_train']['jepa']:.4f}", flush=True)
    payload = {
        "stage": "M2.2e",
        "scope": "pixel JEPA + training-time auxiliary physical readouts; readout heads discarded; RGB+action only at inference; no planner",
        "protocol": "reports/M2_2e_实验方案.md",
        "data_summary": str(args.data.relative_to(ROOT)).replace("\\", "/"),
        "config": {"epochs": args.epochs, "batch_size": 128, "learning_rate": 1e-3, "ema_target": 0.99, "latent_dim": 16, "aux_lambda": args.aux_lambda, "aux_scope": args.aux_scope, "predictor_hidden": args.predictor_hidden, "predictor_layers": args.predictor_layers, "target_indices": TARGET_INDICES, "device": "cuda" if torch.cuda.is_available() else "cpu"},
        "seeds": args.seeds,
        "results": rows,
        "mean_action_nmse": float(np.mean([r["action_nmse"] for r in rows])),
        "mean_persistence_target_nmse": float(np.mean([r["persistence_target_nmse"] for r in rows])),
        "mean_ignore_action_nmse": float(np.mean([r["ignore_action_nmse"] for r in rows])),
        "all_action_better_than_persistence": all(r["action_nmse"] < r["persistence_target_nmse"] for r in rows),
        "all_action_better_than_ignore": all(r["action_nmse"] < r["ignore_action_nmse"] for r in rows),
        "wall_seconds_total": time.perf_counter() - started,
        "note": "Exploratory follow-up to M2.2c/M2.2d. Auxiliary readout heads use training qpos labels; they are not model inputs and are discarded after training. Checkpoints local only.",
    }
    args.json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.json} | total wall={payload['wall_seconds_total']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
