"""M2.2d: frozen linear probes ask what physical quantities are readable from the
already-trained M2.2b state-latent and M2.2c pixel-latent models.

Protocol: reports/M2_2d_探针协议.md (written before this script was run).
No encoder/predictor is updated; only a linear multi-output ridge probe per model seed.
"""

from __future__ import annotations

import json
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from .reach_baseline import REPORTS_DIR, ROOT
from .train_m2_2 import ActionStatePredictor, ResidualActionStatePredictor, StateEncoder
from .train_m2_2c_pixels import PixelEncoder


TARGET_NAMES = ["cube_x", "cube_y", "cube_z", "shoulder", "elbow", "lift", "left_finger", "right_finger"]
QPOS_INDICES = [0, 1, 2, 7, 8, 9, 10, 11]
DISPLAY_UNITS = ["cm", "cm", "cm", "deg", "deg", "cm", "cm", "cm"]
SCALE = np.array([100, 100, 100, 180 / np.pi, 180 / np.pi, 100, 100, 100], dtype=np.float64)
ALPHA = 1.0
REP_NAMES = ["oracle_next_target", "action_predicted", "persistence_target"]


def fit_ridge(z_train: np.ndarray, y_train: np.ndarray, alpha: float = ALPHA):
    """Standardized multi-output linear ridge; no validation-set tuning."""
    z_mean = z_train.mean(0)
    z_std = z_train.std(0).clip(1e-6)
    y_mean = y_train.mean(0)
    y_std = y_train.std(0).clip(1e-6)
    x = (z_train - z_mean) / z_std
    y = (y_train - y_mean) / y_std
    lhs = x.T @ x + alpha * np.eye(x.shape[1])
    w = np.linalg.solve(lhs, x.T @ y)
    def predict(z):
        return ((z - z_mean) / z_std @ w) * y_std + y_mean
    return predict


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_pred - y_true
    rmse = np.sqrt((err ** 2).mean(0))
    r2 = 1 - (err ** 2).sum(0) / ((y_true - y_true.mean(0)) ** 2).sum(0)
    return {
        "rmse_native": rmse.tolist(),
        "rmse_display": (rmse * SCALE).tolist(),
        "r2": r2.tolist(),
        "mean_r2": float(r2.mean()),
        "mean_rmse_display": float((rmse * SCALE).mean()),
    }


def _load_state_reps(seed: int, s_t: np.ndarray, s_next: np.ndarray, actions: np.ndarray, device):
    ckpt = torch.load(ROOT / "experiments/m2_sim/runs" / f"m2_2_state_jepa_seed{seed}.pt", map_location="cpu", weights_only=False)
    enc = StateEncoder(23, latent_dim=16, hidden=64); enc.load_state_dict(ckpt["encoder"]); enc.eval()
    target = StateEncoder(23, latent_dim=16, hidden=64); target.load_state_dict(ckpt["target_encoder"]); target.eval()
    pred = ActionStatePredictor(latent_dim=16, action_dim=5, hidden=64); pred.load_state_dict(ckpt["predictor"]); pred.eval()
    st = torch.from_numpy((s_t - ckpt["state_mean"].numpy()) / ckpt["state_std"].numpy()).float()
    sn = torch.from_numpy((s_next - ckpt["state_mean"].numpy()) / ckpt["state_std"].numpy()).float()
    aa = torch.from_numpy((actions - ckpt["action_mean"].numpy()) / ckpt["action_std"].numpy()).float()
    with torch.no_grad():
        z_next = target(sn)
        z_pred = pred(enc(st), aa)
        z_persist = target(st)
    return {"oracle_next_target": z_next.numpy(), "action_predicted": z_pred.numpy(), "persistence_target": z_persist.numpy()}


def _load_pixel_reps(seed: int, images_t: np.ndarray, images_next: np.ndarray, actions: np.ndarray, device, prefix: str = "m2_2c_pixel_jepa"):
    ckpt = torch.load(ROOT / "experiments/m2_sim/runs" / f"{prefix}_seed{seed}.pt", map_location="cpu", weights_only=False)
    enc = PixelEncoder(latent_dim=16).to(device); enc.load_state_dict(ckpt["encoder"]); enc.eval()
    target = PixelEncoder(latent_dim=16).to(device); target.load_state_dict(ckpt["target_encoder"]); target.eval()
    pcfg = ckpt.get("predictor_config", {"hidden": 64, "num_hidden_layers": 1})
    predictor_cls = ResidualActionStatePredictor if pcfg.get("type") == "residual" else ActionStatePredictor
    pred = predictor_cls(latent_dim=16, action_dim=5, hidden=pcfg.get("hidden", 64), num_hidden_layers=pcfg.get("num_hidden_layers", 1)).to(device); pred.load_state_dict(ckpt["predictor"]); pred.eval()
    a_norm = ((actions - ckpt["action_mean"].numpy()) / ckpt["action_std"].numpy()).astype(np.float32)
    out = {k: [] for k in REP_NAMES}
    bs = 256
    with torch.no_grad():
        for i in range(0, len(images_t), bs):
            xt = torch.from_numpy(np.ascontiguousarray(images_t[i:i + bs])).to(device).float().div_(255).sub_(.5).div_(.5)
            xn = torch.from_numpy(np.ascontiguousarray(images_next[i:i + bs])).to(device).float().div_(255).sub_(.5).div_(.5)
            aa = torch.from_numpy(a_norm[i:i + bs]).to(device)
            out["oracle_next_target"].append(target(xn).cpu())
            out["action_predicted"].append(pred(enc(xt), aa).cpu())
            out["persistence_target"].append(target(xt).cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description="M2.2d/e frozen linear physical probes")
    parser.add_argument("--pixel-prefix", default="m2_2c_pixel_jepa", help="checkpoint filename prefix under experiments/m2_sim/runs (without _seedN.pt)")
    parser.add_argument("--out", type=Path, default=REPORTS_DIR / "m2_2d_probe_results.json")
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.perf_counter()
    raw = np.load(ROOT / "experiments/m2_sim/data/m2_2_trajectories.npz", allow_pickle=False)
    obs = raw["obs"].astype(np.float32)  # (64,91,23)
    actions = raw["actions"].astype(np.float32).reshape(-1, 5)
    seeds = raw["seeds"]
    images = raw["images"]
    ds_meta = json.loads((REPORTS_DIR / "m2_2_dataset.json").read_text(encoding="utf-8"))
    train_seeds = set(ds_meta["train_seeds"])
    train_ep = np.array([int(s) in train_seeds for s in seeds])
    train_mask = np.repeat(train_ep, obs.shape[1] - 1)
    s_t = obs[:, :-1].reshape(-1, obs.shape[-1])
    s_next = obs[:, 1:].reshape(-1, obs.shape[-1])
    qpos_next = obs[:, 1:, :12].reshape(-1, 12)
    y_next = qpos_next[:, QPOS_INDICES].astype(np.float64)
    images_t = np.ascontiguousarray(images[:, :-1]).reshape(-1, 64, 64, 3)
    images_next = np.ascontiguousarray(images[:, 1:]).reshape(-1, 64, 64, 3)
    print(f"device={device} transitions train={train_mask.sum()} val={(~train_mask).sum()} | probe targets={TARGET_NAMES}", flush=True)
    # raw physical persistence context: current qpos as guess for next
    y_cur = obs[:, :-1, :12].reshape(-1, 12)[:, QPOS_INDICES].astype(np.float64)
    raw_persist = metrics(y_next[~train_mask], y_cur[~train_mask])
    rows = []
    for family, loader in (("state", _load_state_reps), ("pixel", _load_pixel_reps)):
        for seed in (0, 1, 2):
            t0 = time.perf_counter()
            reps = loader(seed, s_t, s_next, actions, device) if family == "state" else loader(seed, images_t, images_next, actions, device, args.pixel_prefix)
            probe = fit_ridge(reps["oracle_next_target"][train_mask].astype(np.float64), y_next[train_mask])
            for rep_name in REP_NAMES:
                m = metrics(y_next[~train_mask], probe(reps[rep_name][~train_mask].astype(np.float64)))
                rows.append({"family": family, "seed": seed, "representation": rep_name, **m})
            print(f"{family} seed{seed}: " + " | ".join(f"{r['representation']} meanRMSE={r['mean_rmse_display']:.3f} meanR2={r['mean_r2']:.3f}" for r in rows[-3:]), flush=True)
    aggregated = {}
    for family in ("state", "pixel"):
        for rep in REP_NAMES:
            group = [r for r in rows if r["family"] == family and r["representation"] == rep]
            rmse_disp = np.array([r["rmse_display"] for r in group])  # (3, n_targets)
            r2 = np.array([r["r2"] for r in group])
            aggregated[f"{family}:{rep}"] = {
                "rmse_display_mean": rmse_disp.mean(0).tolist(),
                "rmse_display_std": rmse_disp.std(0, ddof=1).tolist(),
                "r2_mean": r2.mean(0).tolist(),
                "r2_std": r2.std(0, ddof=1).tolist(),
                "mean_r2": float(r2.mean()),
                "mean_rmse_display": float(rmse_disp.mean()),
            }
    payload = {
        "stage": "M2.2d",
        "protocol": "reports/M2_2d_探针协议.md",
        "pixel_checkpoint_prefix": args.pixel_prefix,
        "scope": "frozen linear probes only; no encoder/predictor update; no planner/control",
        "target_names": TARGET_NAMES,
        "qpos_indices": QPOS_INDICES,
        "display_units": DISPLAY_UNITS,
        "alpha": ALPHA,
        "probe": "standardized multi-output linear ridge on 16-D latent; fits per model seed on train target-encoder next latents",
        "train_transitions": int(train_mask.sum()),
        "val_transitions": int((~train_mask).sum()),
        "raw_physical_persistence": raw_persist,
        "rows": rows,
        "aggregated": aggregated,
        "wall_seconds": time.perf_counter() - started,
        "notes": [
            "oracle_next_target uses target encoder on the true next frame: upper-bound readability of the representation fitted by probe.",
            "action_predicted uses the actual trained predictor; persistence_target uses target encoder on current frame as next-latent guess.",
            "State and pixel probes are evaluated separately; latent absolute values are not comparable across families. RMSE in display units is the probe readout error.",
        ],
    }
    out = args.out
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} wall={payload['wall_seconds']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
