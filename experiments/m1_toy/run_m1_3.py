"""Run the frozen M1.3 formal comparison: action-conditioned vs ignore-action.

Every run keeps the M1.2 architecture and training budget unchanged:
    seed in {0, 1, 2}, 30 epochs, batch 256, Adam lr 1e-3, EMA 0.99.
The only change for the ignore-action baseline is that the predictor always
receives an all-zero action vector (same 20-d input / parameter count).

Run from the project root:
    .venv\\Scripts\\python.exe -m experiments.m1_toy.run_m1_3
Then:
    .venv\\Scripts\\python.exe -m experiments.m1_toy.evaluate_m1_3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from .config import PROJECT_ROOT, REPORTS_DIR


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train all six frozen M1.3 runs.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args(argv)
    logs_dir = PROJECT_ROOT / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    records: list[dict] = []
    for variant in ("action", "ignore"):
        for seed in args.seeds:
            run_name = f"m1_3_{variant}_seed{seed}"
            command = [
                sys.executable,
                "-m",
                "experiments.m1_toy.train_m1_2",
                "--seed",
                str(seed),
                "--run-name",
                run_name,
            ]
            if variant == "ignore":
                command.append("--ignore-action")
            print(f"=== running {run_name} ===", flush=True)
            result = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            log_path = logs_dir / f"{run_name}_train.log"
            output = result.stdout + ("\n[stderr]\n" + result.stderr if result.stderr.strip() else "")
            log_path.write_text(output, encoding="utf-8")
            print("\n".join(output.splitlines()[-10:]), flush=True)
            if result.returncode != 0:
                print(f"FAILED {run_name}: exit {result.returncode}; see {log_path}")
                return result.returncode or 1
            metrics_path = REPORTS_DIR / f"{run_name}_metrics.json"
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            final = metrics["final"]
            records.append(
                {
                    "run_name": run_name,
                    "variant": variant,
                    "seed": seed,
                    "val_loss": final["val_loss"],
                    "persistence_loss": final["persistence_loss"],
                    "action_top1_accuracy_when_moved": final["action_top1_accuracy_when_moved"],
                    "elapsed_seconds": metrics["elapsed_seconds"],
                    "peak_cuda_memory_bytes": metrics.get("peak_cuda_memory_bytes"),
                    "log": str(log_path.relative_to(PROJECT_ROOT)),
                }
            )
    summary = {
        "command": "train_m1_2.py with frozen settings, seed 0/1/2; ignore_action baseline adds --ignore-action",
        "variants": records,
        "wall_seconds": time.perf_counter() - started,
    }
    path = REPORTS_DIR / "m1_3_runs.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path} | six runs completed in {summary['wall_seconds']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
