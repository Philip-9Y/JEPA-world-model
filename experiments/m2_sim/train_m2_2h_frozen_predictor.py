"""M2.2h: freeze the M2.2f physically-grounded encoder and train only a new predictor.

Pre-registered plan: reports/M2_2h_实验方案.md. Encoder/target_encoder are not updated.
The ignore-action baseline gets the same predictor capacity, epochs and optimizer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.m1_toy.models import normalized_mse
from .reach_baseline import REPORTS_DIR, ROOT
from .train_m2_2 import ActionStatePredictor, ResidualActionStatePredictor, _train_ignore_predictor
from .train_m2_2c_pixels import PixelEncoder


def _norm_images(x: torch.Tensor, device) -> torch.Tensor:
    return x.to(device).float().div_(255.0).sub_(0.5).div_(0.5)


def _encode_all(model: PixelEncoder, images: torch.Tensor, device, batch: int = 256) -> torch.Tensor:
    outs = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(images), batch):
            outs.append(model(_norm_images(images[i:i + batch], device)))
    return torch.cat(outs, 0)


def main() -> int:
    parser = argparse.ArgumentParser(description="M2.2h freeze grounded encoder, train predictor only")
    parser.add_argument("--source-prefix", default="m2_2f_current_pixel")
    parser.add_argument("--ckpt-prefix", default="m2_2h_frozen_pred")
    parser.add_argument("--out", type=Path, default=REPORTS_DIR / "m2_2h_frozen_results.json")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--residual", action="store_true", help="M2.2i: predict normalized delta from persistence instead of direct output")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.perf_counter()
    raw = np.load(ROOT / "experiments/m2_sim/data/m2_2_trajectories.npz", allow_pickle=False)
    obs = raw["obs"]
    images = raw["images"]
    seeds_ep = raw["seeds"]
    meta = json.loads((REPORTS_DIR / "m2_2_dataset.json").read_text(encoding="utf-8"))
    train_ep = np.array([int(s) in set(meta["train_seeds"]) for s in seeds_ep])
    train_mask = np.repeat(train_ep, obs.shape[1] - 1)
    n = int(train_mask.sum())
    idx_tr = np.nonzero(train_mask)[0]
    idx_va = np.nonzero(~train_mask)[0]
    img_t = torch.from_numpy(np.ascontiguousarray(images[:, :-1]).reshape(-1, 64, 64, 3))
    img_next = torch.from_numpy(np.ascontiguousarray(images[:, 1:]).reshape(-1, 64, 64, 3))
    actions_np = np.asarray(raw["actions"], dtype=np.float32).reshape(-1, 5)
    rows = []
    print(f"device={device} | frozen encoder source={args.source_prefix} | train={n} val={len(idx_va)} | predictor hidden={args.hidden} layers={args.layers} epochs={args.epochs}", flush=True)
    for seed in args.seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        ckpt_path = ROOT / "experiments/m2_sim/runs" / f"{args.source_prefix}_seed{seed}.pt"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        encoder = PixelEncoder(latent_dim=16).to(device); encoder.load_state_dict(ckpt["encoder"]); encoder.eval()
        target = PixelEncoder(latent_dim=16).to(device); target.load_state_dict(ckpt["target_encoder"]); target.eval()
        for p in list(encoder.parameters()) + list(target.parameters()):
            p.requires_grad_(False)
        a_mean = ckpt["action_mean"].to(device); a_std = ckpt["action_std"].to(device)
        actions = ((torch.from_numpy(actions_np) - a_mean.cpu()) / a_std.cpu()).to(device)
        # Fixed latent targets (no gradient through encoder/target for this stage).
        z_t_train = _encode_all(encoder, img_t[torch.from_numpy(idx_tr)], device)
        z_next_train = _encode_all(target, img_next[torch.from_numpy(idx_tr)], device)
        z_t_val = _encode_all(encoder, img_t[torch.from_numpy(idx_va)], device)
        z_next_val = _encode_all(target, img_next[torch.from_numpy(idx_va)], device)
        z_persist_val = _encode_all(target, img_t[torch.from_numpy(idx_va)], device)
        a_train = actions[torch.from_numpy(idx_tr).to(device)]
        a_val = actions[torch.from_numpy(idx_va).to(device)]
        predictor_cls = ResidualActionStatePredictor if args.residual else ActionStatePredictor
        predictor = predictor_cls(latent_dim=16, action_dim=5, hidden=args.hidden, num_hidden_layers=args.layers).to(device)
        optimizer = torch.optim.Adam(predictor.parameters(), lr=1e-3, weight_decay=1e-4)
        t0 = time.perf_counter()
        history = []
        eval_curve = []
        for epoch in range(args.epochs):
            predictor.train()
            perm = torch.randperm(n, device=device)
            losses = []
            for i in range(0, n, args.batch):
                j = perm[i:i + args.batch]
                pred = predictor(z_t_train[j], a_train[j])
                loss = normalized_mse(pred, z_next_train[j])
                optimizer.zero_grad(); loss.backward(); optimizer.step()
                losses.append(float(loss.detach()))
            history.append(float(np.mean(losses)))
            if epoch == 0 or (epoch + 1) % 10 == 0 or epoch == args.epochs - 1:
                predictor.eval()
                with torch.no_grad():
                    va = float((predictor(z_t_val, a_val) - z_next_val).pow(2).mean().item())
                eval_curve.append({"epoch": epoch + 1, "train_mse": history[-1], "val_action_nmse": va})
                print(f"seed {seed} epoch {epoch + 1}/{args.epochs}: train={history[-1]:.6f} val_action={va:.6f}", flush=True)
        train_seconds = time.perf_counter() - t0
        predictor.eval()
        with torch.no_grad():
            pred_va = predictor(z_t_val, a_val)
            action_nmse = float((pred_va - z_next_val).pow(2).mean().item())
            persist_nmse = float((z_persist_val - z_next_val).pow(2).mean().item())
            pred_std = float(predictor(z_t_val, a_val).std(0, unbiased=False).mean().item())
            online_std = float(z_t_val.std(0, unbiased=False).mean().item())
        # Same-capacity ignore-action control, trained on the same fixed latents.
        ignore = _train_ignore_predictor(None, z_t_train, z_next_train, epochs=args.epochs, seed=seed, latent_dim=16, hidden=args.hidden, num_hidden_layers=args.layers).to(device)
        ignore.eval()
        with torch.no_grad():
            zero = torch.zeros((len(z_t_val), 0), dtype=z_t_val.dtype, device=device)
            ignore_nmse = float((ignore(z_t_val, zero) - z_next_val).pow(2).mean().item())
        out_path = ROOT / "experiments/m2_sim/runs" / f"{args.ckpt_prefix}_seed{seed}.pt"
        torch.save({
            "encoder": encoder.state_dict(), "target_encoder": target.state_dict(), "predictor": predictor.state_dict(),
            "action_mean": a_mean.cpu(), "action_std": a_std.cpu(),
            "config": ckpt.get("config", {}), "predictor_config": {"hidden": args.hidden, "num_hidden_layers": args.layers, "type": "residual" if args.residual else "direct"},
            "source_encoder_checkpoint": str(ckpt_path.relative_to(ROOT)).replace("\\", "/"),
            "seed": seed, "stage": "M2.2h",
        }, out_path)
        row = {
            "seed": seed, "epochs": args.epochs, "predictor_hidden": args.hidden, "predictor_layers": args.layers, "predictor_type": "residual" if args.residual else "direct",
            "predictor_params": int(sum(p.numel() for p in predictor.parameters())),
            "encoder_trainable": False,
            "checkpoint": str(out_path.relative_to(ROOT)).replace("\\", "/"),
            "checkpoint_bytes": out_path.stat().st_size, "checkpoint_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
            "action_nmse": action_nmse, "persistence_target_nmse": persist_nmse, "ignore_action_nmse": ignore_nmse,
            "action_vs_persistence_ratio": action_nmse / persist_nmse if persist_nmse else None,
            "action_vs_ignore_ratio": action_nmse / ignore_nmse if ignore_nmse else None,
            "online_latent_std": online_std, "predicted_latent_std": pred_std,
            "train_seconds": train_seconds, "final_train_mse": history[-1],
            "eval_curve": eval_curve,
        }
        rows.append(row)
        print(f"seed {seed}: action={action_nmse:.6f} | persistence={persist_nmse:.6f} | ignore={ignore_nmse:.6f} | ratio_p={action_nmse/persist_nmse:.3f} | predictor_params={row['predictor_params']} | train={train_seconds:.1f}s", flush=True)
    payload = {
        "stage": "M2.2h", "protocol": "reports/M2_2h_实验方案.md",
        "scope": "Two-stage frozen grounded encoder from M2.2f + newly trained predictor only; no encoder updates; probe uses same M2.2d protocol",
        "source_checkpoint_prefix": args.source_prefix,
        "config": {"epochs": args.epochs, "batch_size": args.batch, "hidden": args.hidden, "layers": args.layers, "residual": args.residual, "predictor_type": "residual" if args.residual else "direct", "lr": 1e-3, "weight_decay": 1e-4, "optimizer": "Adam", "loss": "normalized latent MSE", "encoder_frozen": True, "train_transitions": n, "val_transitions": len(idx_va), "device": str(device)},
        "seeds": args.seeds, "results": rows,
        "mean_action_nmse": float(np.mean([r["action_nmse"] for r in rows])),
        "mean_persistence_target_nmse": float(np.mean([r["persistence_target_nmse"] for r in rows])),
        "mean_ignore_action_nmse": float(np.mean([r["ignore_action_nmse"] for r in rows])),
        "all_action_better_than_persistence": all(r["action_nmse"] < r["persistence_target_nmse"] for r in rows),
        "all_action_better_than_ignore": all(r["action_nmse"] < r["ignore_action_nmse"] for r in rows),
        "wall_seconds_total": time.perf_counter() - started,
    }
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out} | wall={payload['wall_seconds_total']:.1f}s | mean action={payload['mean_action_nmse']:.6f} persist={payload['mean_persistence_target_nmse']:.6f} ignore={payload['mean_ignore_action_nmse']:.6f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
