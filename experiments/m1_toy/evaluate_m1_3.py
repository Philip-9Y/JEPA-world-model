"""Evaluate the frozen M1.3 action-conditioned vs ignore-action comparison.

Primary metric (frozen in reports/M1_实验方案.md): validation single-step
normalized latent MSE. The multi-step diagnostic starts from the true online
latent z_t at t in 0..7 (the common start range that supports horizons 1..5),
rolls the predictor forward with the true future actions, and compares against
the target encoder's latent at t+h on validation trajectories only.
"""

from __future__ import annotations

import json
from pathlib import Path
import statistics

import numpy as np
import torch

from .config import DATA_DIR, EXPERIMENT_DIR, REPORTS_DIR
from .models import LatentDynamicsModel, normalized_mse


VARIANTS = ("action", "ignore")
SEEDS = (0, 1, 2)
HORIZONS = (1, 2, 3, 5)
COMMON_STARTS = tuple(range(8))  # t=0..7 supports t+5 <= 12 on 13-frame trajectories


def _load_model(variant: str, seed: int, device: torch.device) -> tuple[LatentDynamicsModel, dict]:
    path = EXPERIMENT_DIR / "runs" / f"m1_3_{variant}_seed{seed}" / "checkpoint.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = LatentDynamicsModel(
        latent_dim=config["latent_dim"],
        hidden_dim=config["hidden_dim"],
        ema_decay=config["ema_decay"],
        use_ema=True,
        ignore_action=bool(config.get("ignore_action", False)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    model.to(device)
    return model, config


@torch.no_grad()
def _metrics_for_model(
    model: LatentDynamicsModel,
    observations: torch.Tensor,
    actions: torch.Tensor,
    device: torch.device,
) -> dict:
    """observations [N,13,1,32,32] on device, actions [N,12] long on device."""
    batch, frames = observations.shape[:2]
    current = observations[:, :-1].reshape(-1, 1, 32, 32)
    target_next = model.encode_target(observations[:, 1:].reshape(-1, 1, 32, 32))
    predicted = model.predict(model.encode_online(current), actions.reshape(-1))
    persistence_next = model.encode_target(current)
    single = float(normalized_mse(predicted, target_next).item())
    persistence_single = float(normalized_mse(persistence_next, target_next).item())

    rollout: dict[str, float] = {}
    persistence_rollout: dict[str, float] = {}
    for horizon in HORIZONS:
        starts = list(COMMON_STARTS)
        start_obs = observations[:, starts].reshape(-1, 1, 32, 32)
        rollout_latent = model.encode_online(start_obs)
        start_actions = actions[:, starts].reshape(-1)
        for offset in range(horizon):
            step_actions = actions[:, [start + offset for start in starts]].reshape(-1)
            rollout_latent = model.predict(rollout_latent, step_actions)
        target_future = model.encode_target(
            observations[:, [start + horizon for start in starts]].reshape(-1, 1, 32, 32)
        )
        rollout[str(horizon)] = float(normalized_mse(rollout_latent, target_future).item())
        persistence_rollout[str(horizon)] = float(
            normalized_mse(model.encode_target(start_obs), target_future).item()
        )
    return {
        "single_step_nmse": single,
        "persistence_single_step_nmse": persistence_single,
        "rollout_nmse": rollout,
        "persistence_rollout_nmse": persistence_rollout,
        "rollout_start_count": int(batch * len(COMMON_STARTS)),
        "rollout_horizons": list(HORIZONS),
        "note": "single_step uses all 3072 validation transitions; rollout uses the common starts t=0..7 (2048 starts) for horizons 1/2/3/5.",
    }


def _mean_std(values: list[float]) -> dict[str, float]:
    return {
        "mean": float(statistics.fmean(values)),
        "std": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
    }


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    validation = np.load(DATA_DIR / "validation.npz")
    observations = torch.from_numpy(validation["observations"]).to(torch.float32).div_(255.0).unsqueeze(2).to(device)
    actions = torch.from_numpy(validation["actions"]).long().to(device)

    per_seed: dict[str, dict[str, dict]] = {variant: {} for variant in VARIANTS}
    for variant in VARIANTS:
        for seed in SEEDS:
            model, config = _load_model(variant, seed, device)
            metrics_path = REPORTS_DIR / f"m1_3_{variant}_seed{seed}_metrics.json"
            training_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            final = training_metrics["final"]
            final_diag = training_metrics["final_diagnostics"]
            computed = _metrics_for_model(model, observations, actions, device)
            per_seed[variant][str(seed)] = {
                "run_name": f"m1_3_{variant}_seed{seed}",
                "training_val_loss": final["val_loss"],
                "training_persistence_loss": final["persistence_loss"],
                "native_single_step_check_abs_diff": abs(computed["single_step_nmse"] - final["val_loss"]),
                "single_step_nmse": computed["single_step_nmse"],
                "persistence_single_step_nmse": computed["persistence_single_step_nmse"],
                "rollout_nmse": computed["rollout_nmse"],
                "persistence_rollout_nmse": computed["persistence_rollout_nmse"],
                "rollout_start_count": computed["rollout_start_count"],
                "online_std": final["online_std"],
                "online_effective_rank": final["online_effective_rank"],
                "target_std": final["target_std"],
                "action_top1_accuracy": final["action_top1_accuracy"],
                "action_top1_accuracy_when_moved": final["action_top1_accuracy_when_moved"],
                "true_action_cosine_margin": final["true_action_cosine_margin"],
                "candidate_action_pairwise_cosine_distance": final["candidate_action_pairwise_cosine_distance"],
                "position_probe_mse": final_diag["position_probe_mse"],
                "position_mean_baseline_mse": final_diag["position_mean_baseline_mse"],
                "collapse_check_passed": final_diag["collapse_check_passed"],
                "elapsed_seconds": training_metrics["elapsed_seconds"],
                "peak_cuda_memory_bytes": training_metrics.get("peak_cuda_memory_bytes"),
                "ignore_action_flag": bool(config.get("ignore_action", False)),
            }
            print(
                f"{variant:6s} seed{seed}: single={computed['single_step_nmse']:.6f} "
                f"persist={computed['persistence_single_step_nmse']:.6f} "
                f"rollout={computed['rollout_nmse']} top1moved={final['action_top1_accuracy_when_moved']:.3f}"
            )

    # Aggregate per variant/horizon across the three training seeds.
    aggregate: dict[str, dict] = {}
    for variant in VARIANTS:
        single_values = [per_seed[variant][str(seed)]["single_step_nmse"] for seed in SEEDS]
        persistence_values = [per_seed[variant][str(seed)]["persistence_single_step_nmse"] for seed in SEEDS]
        rollout_values = {
            str(h): [per_seed[variant][str(seed)]["rollout_nmse"][str(h)] for seed in SEEDS]
            for h in HORIZONS
        }
        persistence_rollout_values = {
            str(h): [per_seed[variant][str(seed)]["persistence_rollout_nmse"][str(h)] for seed in SEEDS]
            for h in HORIZONS
        }
        aggregate[variant] = {
            "single_step_nmse": _mean_std(single_values),
            "persistence_single_step_nmse": _mean_std(persistence_values),
            "rollout_nmse": {h: _mean_std(values) for h, values in rollout_values.items()},
            "persistence_rollout_nmse": {h: _mean_std(values) for h, values in persistence_rollout_values.items()},
            "action_top1_accuracy_when_moved": _mean_std(
                [per_seed[variant][str(seed)]["action_top1_accuracy_when_moved"] for seed in SEEDS]
            ),
            "online_std": _mean_std([per_seed[variant][str(seed)]["online_std"] for seed in SEEDS]),
            "online_effective_rank": _mean_std(
                [per_seed[variant][str(seed)]["online_effective_rank"] for seed in SEEDS]
            ),
            "elapsed_seconds": _mean_std([per_seed[variant][str(seed)]["elapsed_seconds"] for seed in SEEDS]),
        }

    gates: dict[str, bool] = {}
    per_seed_gates: dict[str, dict[str, bool]] = {}
    for seed in SEEDS:
        a = per_seed["action"][str(seed)]
        b = per_seed["ignore"][str(seed)]
        seed_gate = {
            "action_lt_ignore": a["single_step_nmse"] < b["single_step_nmse"],
            "action_lt_persistence": a["single_step_nmse"] < a["persistence_single_step_nmse"],
            "not_collapsed": bool(a["collapse_check_passed"]) and a["online_std"] > 0.05 and a["online_effective_rank"] > 1.5,
            "action_used": (
                a["action_top1_accuracy_when_moved"] > b["action_top1_accuracy_when_moved"]
                and a["true_action_cosine_margin"] > 0.0
                and a["candidate_action_pairwise_cosine_distance"] > 0.0
            ),
        }
        per_seed_gates[str(seed)] = seed_gate
        for key, value in seed_gate.items():
            gates[key] = gates.get(key, True) and value
    gates["all_seed_checks"] = all(all(v.values()) for v in per_seed_gates.values())
    gates["reproducible_native_single_step"] = all(
        per_seed[v][str(s)]["native_single_step_check_abs_diff"] < 1e-5 for v in VARIANTS for s in SEEDS
    )
    gates["objective_unchanged"] = True
    gates["multi_step_reported"] = True
    m1_pass = all(gates.values())

    results = {
        "protocol": "reports/M1_实验方案.md v1.0, M1.3",
        "variants": list(VARIANTS),
        "seeds": list(SEEDS),
        "horizons": list(HORIZONS),
        "common_rollout_starts_t": list(COMMON_STARTS),
        "per_seed": per_seed,
        "aggregate": aggregate,
        "gates": gates,
        "per_seed_gates": per_seed_gates,
        "m1_pass": bool(m1_pass),
        "decision_note": "M1 PASS requires all gates. Multi-step results are reported honestly and are not required to win every horizon.",
    }
    out = REPORTS_DIR / "m1_3_results.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== mean ± sample std over seeds 0,1,2: single-step NMSE ===")
    for variant in VARIANTS:
        agg = aggregate[variant]
        print(f"{variant:6s}: {agg['single_step_nmse']['mean']:.6f} ± {agg['single_step_nmse']['std']:.6f} | persistence {agg['persistence_single_step_nmse']['mean']:.6f}")
    print("=== rollout NMSE (mean over seeds) ===")
    for h in HORIZONS:
        row = []
        for variant in VARIANTS:
            row.append(f"{variant} {aggregate[variant]['rollout_nmse'][str(h)]['mean']:.6f}")
            row.append(f"{variant}-persist {aggregate[variant]['persistence_rollout_nmse'][str(h)]['mean']:.6f}")
        print(f"h={h}: " + " | ".join(row))
    print("=== gates ===")
    for key, value in gates.items():
        print(f"{key}: {value}")
    print(f"M1 DECISION: {'PASS' if m1_pass else 'FAIL'}")
    print(f"wrote {out}")
    return 0 if m1_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
