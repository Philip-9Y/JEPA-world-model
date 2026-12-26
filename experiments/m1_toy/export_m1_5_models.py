"""Write the public manifest of the six M1.5 unit-sphere runs and their local checkpoints."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json

from .config import EXPERIMENT_DIR, PROJECT_ROOT, REPORTS_DIR


def main() -> int:
    results = json.loads((REPORTS_DIR / "m1_5_results.json").read_text(encoding="utf-8"))
    models = []
    for variant in ("action", "ignore"):
        for seed in (0, 1, 2):
            run_name = f"m1_5_{variant}_seed{seed}"
            checkpoint_path = EXPERIMENT_DIR / "runs" / run_name / "checkpoint.pt"
            metrics_path = REPORTS_DIR / f"{run_name}_metrics.json"
            if not checkpoint_path.exists():
                raise FileNotFoundError(f"missing local checkpoint for {run_name}: {checkpoint_path}")
            raw = checkpoint_path.read_bytes()
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            row = results["per_seed"][variant][str(seed)]
            models.append(
                {
                    "runName": run_name,
                    "variant": variant,
                    "variantLabel": "动作条件·单位球" if variant == "action" else "忽略动作·单位球",
                    "seed": seed,
                    "ignoreAction": variant == "ignore",
                    "unitSphere": True,
                    "trainableParams": metrics["parameter_counts"]["trainable"],
                    "epochs": metrics["config"]["epochs"],
                    "singleStepNmse": row["single_step_nmse"],
                    "rolloutH2": row["rollout_nmse"]["2"],
                    "rolloutH5": row["rollout_nmse"]["5"],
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
                }
            )
    payload = {
        "generatedAt": datetime.now().astimezone().isoformat(timespec="seconds"),
        "note": "Six independent M1.5 unit-sphere runs (action and ignore-action, seeds 0/1/2); checkpoints local, metrics/hashes public.",
        "count": len(models),
        "models": models,
    }
    out = REPORTS_DIR / "m1_5_model_manifest.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} | models={len(models)} | distinct sha256={len({m['checkpoint']['sha256'] for m in models})}")
    for m in models:
        print(f"  {m['runName']} | single={m['singleStepNmse']:.6f} h2={m['rolloutH2']:.6f} h5={m['rolloutH5']:.6f} | {m['checkpoint']['sha256'][:16]}…")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
