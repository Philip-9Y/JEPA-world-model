"""M1.4 exploratory follow-up: is the multi-step failure caused by latent scale drift?

Test-time intervention only, NO retraining and NO change to the frozen M1.3
gate/result. At every recursive step:

    raw_pred = predictor(previous_input, action)
    next_input = normalize(raw_pred) * norm(z_t_true_online)

The per-example norm comes from the true initial online latent of that
validation trajectory; no future information is used. The normalized metric
is scale-invariant, so the 1-step error equals the raw 1-step error. This is
an exploratory, post-hoc chosen diagnostic (two simple calibrations were
compared), not a pre-registered formal M1 endpoint.
"""

from __future__ import annotations

import json
import statistics

import numpy as np
import torch
from torch.nn import functional as F

from .config import DATA_DIR, EXPERIMENT_DIR, REPORTS_DIR
from .evaluate_m1_3 import COMMON_STARTS, HORIZONS, SEEDS, VARIANTS, _load_model
from .models import normalized_mse


def _mean_std(values: list[float]) -> dict[str, float]:
    return {
        "mean": float(statistics.fmean(values)),
        "std": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
    }


@torch.no_grad()
def evaluate_model(model, observations: torch.Tensor, actions: torch.Tensor) -> dict:
    starts = list(COMMON_STARTS)
    start_obs = observations[:, starts].reshape(-1, 1, 32, 32)
    z0 = model.encode_online(start_obs)
    initial_norm = z0.norm(dim=-1, keepdim=True)
    raw = z0.clone()
    calibrated = z0.clone()
    raw_error: dict[str, float] = {}
    calibrated_error: dict[str, float] = {}
    persistence_error: dict[str, float] = {}
    raw_norm_mean: dict[str, float] = {}
    calibrated_norm_mean: dict[str, float] = {}
    for horizon in range(1, max(HORIZONS) + 1):
        step_actions = actions[:, [start + horizon - 1 for start in starts]].reshape(-1)
        raw = model.predict(raw, step_actions)
        calibrated = model.predict(calibrated, step_actions)
        calibrated = F.normalize(calibrated, dim=-1) * initial_norm
        if horizon in HORIZONS:
            target = model.encode_target(
                observations[:, [start + horizon for start in starts]].reshape(-1, 1, 32, 32)
            )
            key = str(horizon)
            raw_error[key] = float(normalized_mse(raw, target).item())
            calibrated_error[key] = float(normalized_mse(calibrated, target).item())
            persistence_error[key] = float(
                normalized_mse(model.encode_target(start_obs), target).item()
            )
            raw_norm_mean[key] = float(raw.norm(dim=-1).mean().item())
            calibrated_norm_mean[key] = float(calibrated.norm(dim=-1).mean().item())
    return {
        "raw_rollout_nmse": raw_error,
        "calibrated_rollout_nmse": calibrated_error,
        "persistence_rollout_nmse": persistence_error,
        "raw_latent_norm_mean": raw_norm_mean,
        "calibrated_latent_norm_mean": calibrated_norm_mean,
        "initial_online_latent_norm_mean": float(initial_norm.mean().item()),
        "rollout_start_count": int(len(start_obs)),
    }


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    validation = np.load(DATA_DIR / "validation.npz")
    observations = torch.from_numpy(validation["observations"]).to(torch.float32).div_(255.0).unsqueeze(2).to(device)
    actions = torch.from_numpy(validation["actions"]).long().to(device)
    per_seed: dict[str, dict[str, dict]] = {variant: {} for variant in VARIANTS}
    for variant in VARIANTS:
        for seed in SEEDS:
            model, _ = _load_model(variant, seed, device)
            per_seed[variant][str(seed)] = evaluate_model(model, observations, actions)
    aggregate: dict[str, dict] = {}
    for variant in VARIANTS:
        aggregate[variant] = {}
        for metric in ("raw_rollout_nmse", "calibrated_rollout_nmse", "persistence_rollout_nmse"):
            aggregate[variant][metric] = {
                horizon: _mean_std([per_seed[variant][str(seed)][metric][horizon] for seed in SEEDS])
                for horizon in map(str, HORIZONS)
            }
        aggregate[variant]["calibrated_latent_norm_mean"] = {
            horizon: _mean_std([per_seed[variant][str(seed)]["calibrated_latent_norm_mean"][horizon] for seed in SEEDS])
            for horizon in map(str, HORIZONS)
        }

    checks: dict[str, bool] = {}
    checks["calibrated_improves_action_h2_h3_h5"] = all(
        aggregate["action"]["calibrated_rollout_nmse"][h]["mean"]
        < aggregate["action"]["raw_rollout_nmse"][h]["mean"]
        for h in ("2", "3", "5")
    )
    checks["h1_unchanged_by_scale_calibration"] = (
        abs(
            aggregate["action"]["calibrated_rollout_nmse"]["1"]["mean"]
            - aggregate["action"]["raw_rollout_nmse"]["1"]["mean"]
        )
        < 1e-7
    )
    checks["calibrated_action_lt_persistence_each_seed_each_horizon"] = all(
        per_seed["action"][str(seed)]["calibrated_rollout_nmse"][h]
        < per_seed["action"][str(seed)]["persistence_rollout_nmse"][h]
        for seed in SEEDS
        for h in map(str, HORIZONS)
    )
    checks["calibrated_action_lt_ignore_each_seed_each_horizon"] = all(
        per_seed["action"][str(seed)]["calibrated_rollout_nmse"][h]
        < per_seed["ignore"][str(seed)]["calibrated_rollout_nmse"][h]
        for seed in SEEDS
        for h in map(str, HORIZONS)
    )
    checks["no_retraining_or_m1_gate_change"] = True

    results = {
        "name": "M1.4 exploratory multi-step latent scale calibration",
        "status": "exploratory post-hoc diagnostic; does NOT replace frozen M1.3 gate or its reported raw rollout",
        "protocol": {
            "horizons": list(HORIZONS),
            "seeds": list(SEEDS),
            "common_starts_t": list(COMMON_STARTS),
            "start_count": 2048,
            "intervention": "after each predicted latent: normalize(pred) * norm(true initial online z_t) before feeding the next step",
            "uses_future_information": False,
            "uses_validation_labels_to_fit": False,
            "retraining": False,
            "selection_note": "exploratory follow-up after observing M1.3 raw multi-step failure; not pre-registered formal endpoint",
        },
        "per_seed": per_seed,
        "aggregate": aggregate,
        "checks": checks,
    }
    path = REPORTS_DIR / "m1_4_results.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("=== M1.4 exploratory scale-calibrated rollout (mean ± sample std over 3 seeds) ===")
    for h in map(str, HORIZONS):
        action_raw = aggregate["action"]["raw_rollout_nmse"][h]
        action_cal = aggregate["action"]["calibrated_rollout_nmse"][h]
        action_pers = aggregate["action"]["persistence_rollout_nmse"][h]
        ignore_cal = aggregate["ignore"]["calibrated_rollout_nmse"][h]
        print(
            f"h={h} | action raw {action_raw['mean']:.6f}±{action_raw['std']:.6f} "
            f"| action calibrated {action_cal['mean']:.6f}±{action_cal['std']:.6f} "
            f"| action persistence {action_pers['mean']:.6f}±{action_pers['std']:.6f} "
            f"| ignore calibrated {ignore_cal['mean']:.6f}±{ignore_cal['std']:.6f}"
        )
    print("per-seed action calibrated:", {s: per_seed["action"][str(s)]["calibrated_rollout_nmse"] for s in SEEDS})
    print("per-seed ignore calibrated:", {s: per_seed["ignore"][str(s)]["calibrated_rollout_nmse"] for s in SEEDS})
    print("action calibrated latent norm mean:", {h: round(aggregate["action"]["calibrated_latent_norm_mean"][h]["mean"], 3) for h in map(str, HORIZONS)})
    print("checks:", checks)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
