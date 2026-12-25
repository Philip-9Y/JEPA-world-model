"""Build the frozen M1 toy datasets and write a machine-readable summary.

Run from the project root:
    .venv\\Scripts\\python.exe -m experiments.m1_toy.generate_data
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np

from .config import (
    ACTION_DELTAS,
    ACTION_NAMES,
    DATA_DIR,
    DEFAULT_CONFIG,
    NUM_ACTIONS,
    REPORTS_DIR,
    ToyWorldConfig,
)
from .toy_world import generate_default_splits, generate_split


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_content(split: dict[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for name in ("observations", "actions", "positions", "seeds"):
        array = np.ascontiguousarray(split[name])
        digest.update(name.encode("ascii"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _describe_split(split: dict[str, np.ndarray], config: ToyWorldConfig) -> dict[str, object]:
    observations = split["observations"]
    actions = split["actions"]
    positions = split["positions"]
    n, t_plus_one = observations.shape[:2]
    transitions = n * (t_plus_one - 1)
    start_end = positions[:, 1:] == positions[:, :-1]
    no_movement = np.all(start_end, axis=-1)
    nonzero_per_frame = np.count_nonzero(observations, axis=(2, 3))
    return {
        "n_trajectories": int(n),
        "frames_per_trajectory": int(t_plus_one),
        "transitions_per_trajectory": int(t_plus_one - 1),
        "total_transitions": int(transitions),
        "observations_shape": list(observations.shape),
        "observations_dtype": str(observations.dtype),
        "observations_values": [int(v) for v in np.unique(observations)],
        "nonzero_pixels_per_frame_all_equal_expected": bool(
            np.all(nonzero_per_frame == config.cell_pixels**2)
        ),
        "actions_shape": list(actions.shape),
        "actions_dtype": str(actions.dtype),
        "action_counts": [int(x) for x in np.bincount(actions.ravel(), minlength=NUM_ACTIONS)],
        "positions_shape": list(positions.shape),
        "positions_dtype": str(positions.dtype),
        "position_min": [int(x) for x in positions.reshape(-1, 2).min(axis=0)],
        "position_max": [int(x) for x in positions.reshape(-1, 2).max(axis=0)],
        "unique_start_positions": int(len(np.unique(positions[:, 0, :], axis=0))),
        "unique_positions_visited": int(len(np.unique(positions.reshape(-1, 2), axis=0))),
        "no_movement_fraction": float(no_movement.mean()),
        "seeds_first_last": [int(split["seeds"][0]), int(split["seeds"][-1])],
        "content_sha256": _sha256_content(split),
    }


def _trajectory_signatures(split: dict[str, np.ndarray]) -> set[tuple[int, int, bytes]]:
    return {
        (int(start[0]), int(start[1]), actions.tobytes())
        for start, actions in zip(split["positions"][:, 0, :], split["actions"])
    }


def _ascii_grid(position: tuple[int, int], config: ToyWorldConfig) -> str:
    lines = []
    for row in range(config.grid_size):
        cells = ["O" if (row, col) == position else "." for col in range(config.grid_size)]
        lines.append(" ".join(cells))
    return "\n".join(lines)


def main() -> int:
    config = DEFAULT_CONFIG
    train, validation = generate_default_splits(config)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    train_path = DATA_DIR / "train.npz"
    val_path = DATA_DIR / "validation.npz"
    np.savez_compressed(train_path, **train)
    np.savez_compressed(val_path, **validation)

    # Deterministic regeneration check on a subset of the actual training seeds.
    regen = generate_split(train["seeds"][:16], config)
    deterministic_subset = all(
        np.array_equal(regen[name], train[name][:16])
        for name in ("observations", "actions", "positions", "seeds")
    )
    train_signatures = _trajectory_signatures(train)
    val_signatures = _trajectory_signatures(validation)
    summary = {
        "protocol_version": "M1.0 v1.0 (frozen 2026-12-25)",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "config": {
            **asdict(config),
            "image_size": config.image_size,
            "num_actions": NUM_ACTIONS,
            "action_names": list(ACTION_NAMES),
            "action_deltas_row_col": [list(delta) for delta in ACTION_DELTAS],
        },
        "splits": {
            "train": _describe_split(train, config),
            "validation": _describe_split(validation, config),
        },
        "checks": {
            "train_validation_seeds_disjoint": bool(set(config.train_seeds()).isdisjoint(config.val_seeds())),
            "regeneration_matches_first_16_training_trajectories": bool(deterministic_subset),
            "train_validation_duplicate_start_action_sequences": int(len(train_signatures & val_signatures)),
            "all_action_values_valid": bool(
                train["actions"].min() >= 0
                and validation["actions"].min() >= 0
                and train["actions"].max() < NUM_ACTIONS
                and validation["actions"].max() < NUM_ACTIONS
            ),
            "all_positions_inside_grid": bool(
                train["positions"].min() >= 0
                and validation["positions"].min() >= 0
                and train["positions"].max() < config.grid_size
                and validation["positions"].max() < config.grid_size
            ),
        },
        "files": {
            "train": {"path": str(train_path.relative_to(REPORTS_DIR.parent)), "bytes": train_path.stat().st_size, "sha256": _sha256_file(train_path)},
            "validation": {"path": str(val_path.relative_to(REPORTS_DIR.parent)), "bytes": val_path.stat().st_size, "sha256": _sha256_file(val_path)},
        },
    }
    summary_path = REPORTS_DIR / "m1_1_data_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("=== M1.1 toy world data generated ===")
    print(f"World: {config.grid_size}x{config.grid_size} grid, {config.cell_pixels}x{config.cell_pixels} pixels/cell -> {config.image_size}x{config.image_size} images")
    print("Actions: " + ", ".join(f"{i}={name}" for i, name in enumerate(ACTION_NAMES)))
    for name in ("train", "validation"):
        info = summary["splits"][name]
        print(f"{name}: {info['n_trajectories']} trajectories, {info['frames_per_trajectory']} frames each, {info['total_transitions']} transitions")
        print(f"  actions counts={info['action_counts']} | no-movement fraction={info['no_movement_fraction']:.3f} | unique start positions={info['unique_start_positions']}")
        print(f"  observations={info['observations_shape']} {info['observations_dtype']} values={info['observations_values']}")
        print(f"  content sha256={info['content_sha256']}")
        print(f"  file={summary['files'][name]['path']} ({summary['files'][name]['bytes']} bytes)")
    print("Checks:")
    for key, value in summary["checks"].items():
        print(f"  {key}: {value}")
    print("Summary JSON: reports/m1_1_data_summary.json")

    # A tiny human-readable sample from the first generated validation trajectory.
    first_start = tuple(int(x) for x in validation["positions"][0, 0])
    first_after = tuple(int(x) for x in validation["positions"][0, 1])
    first_action = ACTION_NAMES[int(validation["actions"][0, 0])]
    print(f"Sample validation[0]: start={first_start}, first action={first_action}, next={first_after}")
    print("Start grid (. empty, O object):")
    print(_ascii_grid(first_start, config))
    print("After first action:")
    print(_ascii_grid(first_after, config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
