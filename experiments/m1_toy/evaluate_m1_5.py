"""Evaluate the frozen M1.5 unit-sphere latent-dynamics experiment.

Pre-registered plan: reports/M1_5_实验方案.md (written before training the six
M1.5 runs). This is a follow-up engineering experiment; M1.3's gate/result is
not changed.
"""

from __future__ import annotations

import json
import statistics

import numpy as np
import torch

from .config import DATA_DIR, EXPERIMENT_DIR, REPORTS_DIR
from .evaluate_m1_3 import COMMON_STARTS, HORIZONS, SEEDS, VARIANTS, _metrics_for_model
from .models import LatentDynamicsModel


def _load_unit_model(variant: str, seed: int, device: torch.device) -> LatentDynamicsModel:
    path = EXPERIMENT_DIR / "runs" / f"m1_5_{variant}_seed{seed}" / "checkpoint.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    c = checkpoint["config"]
    model = LatentDynamicsModel(
        latent_dim=c["latent_dim"],
        hidden_dim=c["hidden_dim"],
        ema_decay=c["ema_decay"],
        use_ema=True,
        ignore_action=bool(c.get("ignore_action", False)),
        unit_sphere=bool(c.get("unit_sphere", False)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    model.to(device)
    return model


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
            model = _load_unit_model(variant, seed, device)
            training_metrics = json.loads((REPORTS_DIR / f"m1_5_{variant}_seed{seed}_metrics.json").read_text(encoding="utf-8"))
            final = training_metrics["final"]
            diagnostics = training_metrics["final_diagnostics"]
            computed = _metrics_for_model(model, observations, actions, device)
            per_seed[variant][str(seed)] = {
                "run_name": f"m1_5_{variant}_seed{seed}",
                "training_val_loss": final["val_loss"],
                "single_step_nmse": computed["single_step_nmse"],
                "persistence_single_step_nmse": computed["persistence_single_step_nmse"],
                "rollout_nmse": computed["rollout_nmse"],
                "persistence_rollout_nmse": computed["persistence_rollout_nmse"],
                "online_std": final["online_std"],
                "online_effective_rank": final["online_effective_rank"],
                "action_top1_accuracy": final["action_top1_accuracy"],
                "action_top1_accuracy_when_moved": final["action_top1_accuracy_when_moved"],
                "true_action_cosine_margin": final["true_action_cosine_margin"],
                "candidate_action_pairwise_cosine_distance": final["candidate_action_pairwise_cosine_distance"],
                "position_probe_mse": diagnostics["position_probe_mse"],
                "position_mean_baseline_mse": diagnostics["position_mean_baseline_mse"],
                "collapse_check_passed": diagnostics["collapse_check_passed"],
                "elapsed_seconds": training_metrics["elapsed_seconds"],
                "peak_cuda_memory_bytes": training_metrics.get("peak_cuda_memory_bytes"),
            }
            print(
                f"{variant:6s} seed{seed}: single={computed['single_step_nmse']:.6f} "
                f"persist={computed['persistence_single_step_nmse']:.6f} "
                f"rollout={computed['rollout_nmse']} top1moved={final['action_top1_accuracy_when_moved']:.3f}"
            )

    aggregate: dict[str, dict] = {}
    for variant in VARIANTS:
        aggregate[variant] = {
            "single_step_nmse": _mean_std([per_seed[variant][str(s)]["single_step_nmse"] for s in SEEDS]),
            "persistence_single_step_nmse": _mean_std([per_seed[variant][str(s)]["persistence_single_step_nmse"] for s in SEEDS]),
            "rollout_nmse": {str(h): _mean_std([per_seed[variant][str(s)]["rollout_nmse"][str(h)] for s in SEEDS]) for h in HORIZONS},
            "persistence_rollout_nmse": {str(h): _mean_std([per_seed[variant][str(s)]["persistence_rollout_nmse"][str(h)] for s in SEEDS]) for h in HORIZONS},
            "action_top1_accuracy_when_moved": _mean_std([per_seed[variant][str(s)]["action_top1_accuracy_when_moved"] for s in SEEDS]),
            "online_std": _mean_std([per_seed[variant][str(s)]["online_std"] for s in SEEDS]),
            "online_effective_rank": _mean_std([per_seed[variant][str(s)]["online_effective_rank"] for s in SEEDS]),
            "elapsed_seconds": _mean_std([per_seed[variant][str(s)]["elapsed_seconds"] for s in SEEDS]),
        }
    m13 = json.loads((REPORTS_DIR / "m1_3_results.json").read_text(encoding="utf-8"))
    m14 = json.loads((REPORTS_DIR / "m1_4_results.json").read_text(encoding="utf-8"))

    gates: dict[str, bool] = {
        "single_step_mean_le_0.007511": aggregate["action"]["single_step_nmse"]["mean"] <= 0.007511,
        "action_lt_ignore_single_each_seed": all(
            per_seed["action"][str(s)]["single_step_nmse"] < per_seed["ignore"][str(s)]["single_step_nmse"] for s in SEEDS
        ),
        "action_lt_persistence_single_each_seed": all(
            per_seed["action"][str(s)]["single_step_nmse"] < per_seed["action"][str(s)]["persistence_single_step_nmse"] for s in SEEDS
        ),
        "rollout_mean_h235_lt_persistence": all(
            aggregate["action"]["rollout_nmse"][str(h)]["mean"] < aggregate["action"]["persistence_rollout_nmse"][str(h)]["mean"]
            for h in (2, 3, 5)
        ),
        "rollout_each_seed_h235_lt_persistence": all(
            per_seed["action"][str(s)]["rollout_nmse"][str(h)] < per_seed["action"][str(s)]["persistence_rollout_nmse"][str(h)]
            for s in SEEDS for h in (2, 3, 5)
        ),
        "rollout_mean_h235_lt_m13_action_raw": all(
            aggregate["action"]["rollout_nmse"][str(h)]["mean"] < m13["aggregate"]["action"]["rollout_nmse"][str(h)]["mean"]
            for h in (2, 3, 5)
        ),
        "healthy_representation_and_action_use": all(
            per_seed["action"][str(s)]["online_std"] > 0.05
            and per_seed["action"][str(s)]["online_effective_rank"] > 1.5
            and per_seed["action"][str(s)]["position_probe_mse"] < per_seed["action"][str(s)]["position_mean_baseline_mse"]
            and per_seed["action"][str(s)]["action_top1_accuracy_when_moved"] > per_seed["ignore"][str(s)]["action_top1_accuracy_when_moved"]
            and per_seed["action"][str(s)]["candidate_action_pairwise_cosine_distance"] > 0.0
            and per_seed["action"][str(s)]["true_action_cosine_margin"] > 0.0
            for s in SEEDS
        ),
    }
    m15_success = all(gates.values())
    # Facultative honest comparison with the action-free unit-sphere baseline.
    action_vs_unit_ignore = {
        str(h): {
            "action_mean": aggregate["action"]["rollout_nmse"][str(h)]["mean"],
            "ignore_unit_mean": aggregate["ignore"]["rollout_nmse"][str(h)]["mean"],
            "action_lower_on_mean": aggregate["action"]["rollout_nmse"][str(h)]["mean"] < aggregate["ignore"]["rollout_nmse"][str(h)]["mean"],
            "action_lower_each_seed": all(
                per_seed["action"][str(s)]["rollout_nmse"][str(h)] < per_seed["ignore"][str(s)]["rollout_nmse"][str(h)] for s in SEEDS
            ),
        }
        for h in HORIZONS
    }
    results = {
        "name": "M1.5 unit-sphere latent dynamics (training-time scale consistency)",
        "protocol": "reports/M1_5_实验方案.md (pre-registered before results)",
        "status": "exploratory follow-up engineering experiment; does not alter frozen M1.3 gate/result",
        "per_seed": per_seed,
        "aggregate": aggregate,
        "gates": gates,
        "m15_success": bool(m15_success),
        "action_vs_unit_ignore": action_vs_unit_ignore,
        "references": {
            "m13_action_raw_mean": {h: m13["aggregate"]["action"]["rollout_nmse"][h]["mean"] for h in map(str, HORIZONS)},
            "m14_action_calibrated_mean": {h: m14["aggregate"]["action"]["calibrated_rollout_nmse"][h]["mean"] for h in map(str, HORIZONS)},
            "m14_ignore_calibrated_mean": {h: m14["aggregate"]["ignore"]["calibrated_rollout_nmse"][h]["mean"] for h in map(str, HORIZONS)},
        },
    }
    out = REPORTS_DIR / "m1_5_results.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== M1.5 aggregate across seeds (mean ± sample std) ===")
    print("single NMSE action:", aggregate["action"]["single_step_nmse"], "| ignore:", aggregate["ignore"]["single_step_nmse"])
    for h in map(str, HORIZONS):
        print(
            f"h={h}: action {aggregate['action']['rollout_nmse'][h]} | action-persist {aggregate['action']['persistence_rollout_nmse'][h]} "
            f"| unit-ignore {aggregate['ignore']['rollout_nmse'][h]}"
        )
    print("gates:", gates)
    print("M1.5 scheme success:", m15_success)
    print("action vs unit-ignore:", action_vs_unit_ignore)
    print("wrote", out)
    return 0 if m15_success else 2


if __name__ == "__main__":
    raise SystemExit(main())
