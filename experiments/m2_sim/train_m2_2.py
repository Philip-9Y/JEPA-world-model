"""M2.2b: tiny state-based action-conditioned latent dynamics baseline on M2.2a data.

This is deliberately a *structured-state* JEPA baseline, not a pixel encoder yet:
  state: simulator qpos(12)+qvel(11) -> online MLP encoder -> L2-normalized 16-D latent
  action: 5 continuous position-servo targets -> predictor together with latent
  target: EMA target encoder on the next state, normalized latent MSE loss

The dataset also contains RGB frames for the later vision experiment; this small
baseline checks whether action-conditioned latent prediction is learnable at all.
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


class StateEncoder(nn.Module):
    def __init__(self, in_dim: int, latent_dim: int = 16, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(), nn.Linear(hidden, latent_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.normalize(self.net(x), dim=-1)


class ActionStatePredictor(nn.Module):
    def __init__(self, latent_dim: int = 16, action_dim: int = 5, hidden: int = 64, num_hidden_layers: int = 1):
        super().__init__()
        if num_hidden_layers < 1:
            raise ValueError("num_hidden_layers must be >= 1")
        layers = [nn.Linear(latent_dim + action_dim, hidden), nn.SiLU()]
        for _ in range(num_hidden_layers - 1):
            layers += [nn.Linear(hidden, hidden), nn.SiLU()]
        layers.append(nn.Linear(hidden, latent_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.normalize(self.net(torch.cat([z, action], dim=-1)), dim=-1)


class ResidualActionStatePredictor(nn.Module):
    """Predict a small normalized-sphere delta from persistence: normalize(z + net([z,a])).

    Last layer is zero-initialized, so before training the predictor is exactly
    persistence. This gives the baseline a strong inductive bias while still
    allowing action-conditioned corrections. Default architecture is unchanged
    for all earlier stages; only M2.2i opts into this class explicitly.
    """

    def __init__(self, latent_dim: int = 16, action_dim: int = 5, hidden: int = 128, num_hidden_layers: int = 1):
        super().__init__()
        if num_hidden_layers < 1:
            raise ValueError("num_hidden_layers must be >= 1")
        layers = [nn.Linear(latent_dim + action_dim, hidden), nn.SiLU()]
        for _ in range(num_hidden_layers - 1):
            layers += [nn.Linear(hidden, hidden), nn.SiLU()]
        last = nn.Linear(hidden, latent_dim)
        nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)
        layers.append(last)
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        delta = self.net(torch.cat([z, action], dim=-1))
        return torch.nn.functional.normalize(z + delta, dim=-1)


def _load_data(path: Path):
    ds = np.load(path, allow_pickle=False)
    obs = np.asarray(ds["obs"], dtype=np.float32)
    actions = np.asarray(ds["actions"], dtype=np.float32)
    seeds = np.asarray(ds["seeds"], dtype=np.int64)
    summary = json.loads((REPORTS_DIR / "m2_2_dataset.json").read_text(encoding="utf-8"))
    train_seeds = set(summary["train_seeds"])
    is_train = np.array([int(s) in train_seeds for s in seeds], dtype=bool)
    phases = np.asarray(ds["phases"])
    # episode-major flattening: (episode, transition)
    def flat(x):
        return torch.from_numpy(x.reshape((-1,) + x.shape[2:]))
    s_t = flat(obs[:, :-1])
    s_next = flat(obs[:, 1:])
    a = flat(actions)
    ep_mask = torch.from_numpy(np.repeat(is_train, obs.shape[1] - 1))
    phase_flat = np.tile(phases[:-1], len(seeds))
    return {
        "obs": obs,
        "actions": actions,
        "seeds": seeds,
        "is_train": is_train,
        "s_t": s_t,
        "s_next": s_next,
        "a": a,
        "ep_mask": ep_mask,
        "phase_flat": phase_flat,
        "summary": summary,
    }


def _normalizers(d: dict):
    train_obs = d["obs"][d["is_train"]].reshape(-1, d["obs"].shape[-1])
    train_a = d["actions"][d["is_train"]].reshape(-1, d["actions"].shape[-1])
    return (
        torch.from_numpy(train_obs.mean(0)),
        torch.from_numpy(train_obs.std(0).clip(1e-3)),
        torch.from_numpy(train_a.mean(0)),
        torch.from_numpy(train_a.std(0).clip(1e-3)),
    )


def _train_ignore_predictor(target_encoder, z_t_train, z_next_train, epochs: int, seed: int, latent_dim=16, hidden=64, num_hidden_layers: int = 1):
    """Train same predictor WITHOUT action, on the frozen shared target latents."""
    torch.manual_seed(seed + 1000)
    model = ActionStatePredictor(latent_dim=latent_dim, action_dim=0, hidden=hidden, num_hidden_layers=num_hidden_layers).to(z_t_train.device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    n = len(z_t_train)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 256):
            idx = perm[i : i + 256]
            # feed empty action tensor: ActionStatePredictor's linear is built with action_dim=0
            zero_a = torch.zeros((len(idx), 0), dtype=z_t_train.dtype, device=z_t_train.device)
            pred = model(z_t_train[idx], zero_a)
            loss = normalized_mse(pred, z_next_train[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    return model


def run_seed(seed: int, d: dict, epochs: int = 80, latent_dim: int = 16, hidden: int = 64) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cpu")
    s_mean, s_std, a_mean, a_std = _normalizers(d)
    st = ((d["s_t"] - s_mean) / s_std).to(device)
    sn = ((d["s_next"] - s_mean) / s_std).to(device)
    aa = ((d["a"] - a_mean) / a_std).to(device)
    train_mask = d["ep_mask"].to(device)
    val_mask = ~train_mask
    st_tr, sn_tr, a_tr = st[train_mask], sn[train_mask], aa[train_mask]
    st_va, sn_va, a_va = st[val_mask], sn[val_mask], aa[val_mask]
    encoder = StateEncoder(st.shape[-1], latent_dim=latent_dim, hidden=hidden).to(device)
    target_encoder = copy.deepcopy(encoder).to(device)
    for p in target_encoder.parameters():
        p.requires_grad_(False)
    predictor = ActionStatePredictor(latent_dim=latent_dim, action_dim=aa.shape[-1], hidden=hidden).to(device)
    optimizer = torch.optim.Adam(list(encoder.parameters()) + list(predictor.parameters()), lr=1e-3, weight_decay=1e-4)
    n_train = len(st_tr)
    started = time.perf_counter()
    losses = []
    for epoch in range(epochs):
        encoder.train(); predictor.train()
        perm = torch.randperm(n_train)
        for i in range(0, n_train, 256):
            idx = perm[i : i + 256]
            z = encoder(st_tr[idx])
            target_z = target_encoder(sn_tr[idx]).detach()
            pred_z = predictor(z, a_tr[idx])
            loss = normalized_mse(pred_z, target_z) + 0.1 * variance_regularizer(z)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            # EMA target encoder update
            with torch.no_grad():
                for tp, op in zip(target_encoder.parameters(), encoder.parameters()):
                    tp.data.mul_(0.99).add_(op.data, alpha=0.01)
        losses.append(float(loss.detach()))
    train_seconds = time.perf_counter() - started
    encoder.eval(); predictor.eval(); target_encoder.eval()
    with torch.no_grad():
        z_t_va = encoder(st_va)
        z_t_tr = encoder(st_tr)
        z_next_va = target_encoder(sn_va)
        z_cur_target_va = target_encoder(st_va)
        pred_z_va = predictor(z_t_va, a_va)
        action_nmse = float((pred_z_va - z_next_va).pow(2).mean().item())
        persistence_nmse = float((z_cur_target_va - z_next_va).pow(2).mean().item())
        # Also compare to persistence of the online representation (same family as input side).
        persistence_online_nmse = float((z_t_va - z_next_va).pow(2).mean().item())
        # Ignore-action predictor trained on frozen target latent pairs (uses the same target latents).
        z_tr_target = target_encoder(st_tr)
        z_next_tr = target_encoder(sn_tr)
        # per-phase errors for the action-conditioned model
        val_phases = d["phase_flat"][d["ep_mask"].numpy() == False]
        per_phase = {}
        for ph in ("approach", "descend", "close", "lift", "hold"):
            m = val_phases == ph
            if m.any():
                per_phase[ph] = float((pred_z_va[m] - z_next_va[m]).pow(2).mean().item())
        online_std = float(z_t_va.std(dim=0, unbiased=False).mean().item())
        target_std = float(z_next_va.std(dim=0, unbiased=False).mean().item())
    # This baseline has its own trainable predictor, so it must run outside no_grad.
    ignore_model = _train_ignore_predictor(target_encoder, z_tr_target, z_next_tr, epochs=epochs, seed=seed, latent_dim=latent_dim, hidden=hidden).to(device)
    ignore_model.eval()
    with torch.no_grad():
        ignore_pred = ignore_model(z_cur_target_va, torch.zeros((len(z_cur_target_va), 0), dtype=z_cur_target_va.dtype))
        ignore_nmse = float((ignore_pred - z_next_va).pow(2).mean().item())
    result = {
        "seed": seed,
        "epochs": epochs,
        "latent_dim": latent_dim,
        "hidden": hidden,
        "trainable_params": int(sum(p.numel() for p in encoder.parameters()) + sum(p.numel() for p in predictor.parameters())),
        "train_transitions": int(train_mask.sum().item()),
        "val_transitions": int(val_mask.sum().item()),
        "action_nmse": action_nmse,
        "persistence_target_nmse": persistence_nmse,
        "persistence_online_nmse": persistence_online_nmse,
        "ignore_action_nmse": ignore_nmse,
        "action_vs_persistence_ratio": action_nmse / persistence_nmse if persistence_nmse else None,
        "action_vs_ignore_ratio": action_nmse / ignore_nmse if ignore_nmse else None,
        "per_phase_action_nmse": per_phase,
        "online_latent_std": online_std,
        "target_latent_std": target_std,
        "train_seconds": train_seconds,
        "last_train_batch_loss": losses[-1],
        "first_train_batch_loss": losses[0],
    }
    # checkpoint for later planning/analysis, local only
    ckpt_dir = ROOT / "experiments" / "m2_sim" / "runs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"m2_2_state_jepa_seed{seed}.pt"
    torch.save(
        {
            "encoder": encoder.state_dict(),
            "predictor": predictor.state_dict(),
            "target_encoder": target_encoder.state_dict(),
            "state_mean": s_mean, "state_std": s_std, "action_mean": a_mean, "action_std": a_std,
            "config": {"latent_dim": latent_dim, "hidden": hidden, "state_dim": int(st.shape[-1]), "action_dim": int(aa.shape[-1])},
            "seed": seed,
        },
        ckpt_path,
    )
    result["checkpoint"] = str(ckpt_path.relative_to(ROOT)).replace("\\", "/")
    result["checkpoint_bytes"] = ckpt_path.stat().st_size
    result["checkpoint_sha256"] = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Train M2.2b state-latent action-conditioned dynamics baseline")
    parser.add_argument("--data", type=Path, default=ROOT / "experiments" / "m2_sim" / "data" / "m2_2_trajectories.npz")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--json", type=Path, default=REPORTS_DIR / "m2_2_dynamics_results.json")
    args = parser.parse_args()
    torch.set_num_threads(4)
    started = time.perf_counter()
    d = _load_data(args.data)
    rows = []
    for seed in args.seeds:
        row = run_seed(seed, d, epochs=args.epochs)
        rows.append(row)
        print(f"seed {seed}: action={row['action_nmse']:.6f} | persistence(target)={row['persistence_target_nmse']:.6f} | ignore-action={row['ignore_action_nmse']:.6f} | ratio_vs_persist={row['action_vs_persistence_ratio']:.3f} | train={row['train_seconds']:.2f}s")
    payload = {
        "stage": "M2.2b",
        "scope": "structured simulator-state JEPA baseline; RGB frames collected but NOT used by this model yet",
        "data_summary": str(args.data.relative_to(ROOT)).replace("\\", "/"),
        "config": {"epochs": args.epochs, "batch_size": 256, "learning_rate": 1e-3, "ema_target": 0.99, "latent_dim": 16, "hidden": 64, "loss": "normalized latent MSE + 0.1 variance regularizer", "device": "cpu"},
        "seeds": args.seeds,
        "results": rows,
        "mean_action_nmse": float(np.mean([r["action_nmse"] for r in rows])),
        "mean_persistence_target_nmse": float(np.mean([r["persistence_target_nmse"] for r in rows])),
        "mean_ignore_action_nmse": float(np.mean([r["ignore_action_nmse"] for r in rows])),
        "all_action_better_than_persistence": all(r["action_nmse"] < r["persistence_target_nmse"] for r in rows),
        "all_action_better_than_ignore": all(r["action_nmse"] < r["ignore_action_nmse"] for r in rows),
        "wall_seconds_total": time.perf_counter() - started,
        "note": "Exploratory baseline, not a pre-registered gate. Validation seeds disjoint from training. Checkpoints local, not committed.",
    }
    args.json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.json} | total wall={payload['wall_seconds_total']:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
