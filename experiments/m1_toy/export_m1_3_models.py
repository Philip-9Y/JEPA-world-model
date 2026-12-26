"""Write a public manifest of the six M1.3 runs (metrics + local checkpoint evidence).

Checkpoints themselves stay in ignored local runs/ directories. This manifest
lets the offline model lab show that the six runs are six distinct saved models,
which files back them, and their frozen evaluation metrics.
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path

from .config import EXPERIMENT_DIR, PROJECT_ROOT, REPORTS_DIR


MANIFEST_PATH = REPORTS_DIR / "m1_3_model_manifest.json"
RESULTS_PATH = REPORTS_DIR / "m1_3_results.json"
VARIANTS = ("action", "ignore")
SEEDS = (0, 1, 2)


def main() -> int:
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    models = []
    for variant in VARIANTS:
        for seed in SEEDS:
            run_name = f"m1_3_{variant}_seed{seed}"
            checkpoint_path = EXPERIMENT_DIR / "runs" / run_name / "checkpoint.pt"
            metrics_path = REPORTS_DIR / f"{run_name}_metrics.json"
            if not checkpoint_path.exists():
                raise FileNotFoundError(f"missing local checkpoint for {run_name}: {checkpoint_path}")
            if not metrics_path.exists():
                raise FileNotFoundError(f"missing metrics for {run_name}: {metrics_path}")
            raw = checkpoint_path.read_bytes()
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            row = results["per_seed"][variant][str(seed)]
            models.append(
                {
                    "runName": run_name,
                    "variant": variant,
                    "variantLabel": "动作条件模型" if variant == "action" else "忽略动作基线",
                    "seed": seed,
                    "ignoreAction": variant == "ignore",
                    "trainableParams": metrics["parameter_counts"]["trainable"],
                    "totalStoredParams": metrics["parameter_counts"]["online_encoder"]
                    + metrics["parameter_counts"]["target_encoder"]
                    + metrics["parameter_counts"]["predictor"],
                    "epochs": metrics["config"]["epochs"],
                    "singleStepNmse": row["single_step_nmse"],
                    "persistenceSingleStepNmse": row["persistence_single_step_nmse"],
                    "actionTop1Moved": row["action_top1_accuracy_when_moved"],
                    "onlineStd": row["online_std"],
                    "onlineEffectiveRank": row["online_effective_rank"],
                    "elapsedSeconds": row["elapsed_seconds"],
                    "checkpoint": {
                        "path": checkpoint_path.relative_to(PROJECT_ROOT).as_posix(),
                        "bytes": len(raw),
                        "sha256": hashlib.sha256(raw).hexdigest(),
                        "modifiedAt": datetime.fromtimestamp(checkpoint_path.stat().st_mtime)
                        .astimezone()
                        .isoformat(timespec="seconds"),
                        "inGit": False,
                    },
                    "metricsPath": metrics_path.relative_to(PROJECT_ROOT).as_posix(),
                    "metricsInGit": True,
                    "metricsConsistentWithResults": abs(row["single_step_nmse"] - metrics["final"]["val_loss"]) < 1e-5,
                }
            )
    payload = {
        "generatedAt": datetime.now().astimezone().isoformat(timespec="seconds"),
        "note": "Six independent trained runs: action-conditioned and ignore-action, seeds 0/1/2. Checkpoints are local (Git-ignored); metrics and hashes are public evidence.",
        "count": len(models),
        "checkpointBytesEach": models[0]["checkpoint"]["bytes"],
        "models": models,
    }
    MANIFEST_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {MANIFEST_PATH} | models={len(models)}")
    for model in models:
        print(
            f"  {model['runName']} | val_loss={model['singleStepNmse']:.6f} "
            f"| checkpoint={model['checkpoint']['bytes']} bytes sha256={model['checkpoint']['sha256'][:16]}…"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
