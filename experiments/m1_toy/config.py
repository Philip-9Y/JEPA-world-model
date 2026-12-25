"""Frozen configuration for the M1 toy world and its data splits.

These values belong to protocol M1.0 v1.0 (2026-12-25). Do not silently
change them after seeing model results; record any deliberate change.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parents[1]
DATA_DIR = EXPERIMENT_DIR / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Action ids are stable: 0=up, 1=down, 2=left, 3=right.
# Positions use (row, col); row 0 is the top row.
ACTION_NAMES = ("up", "down", "left", "right")
ACTION_DELTAS = ((-1, 0), (1, 0), (0, -1), (0, 1))
NUM_ACTIONS = len(ACTION_NAMES)


@dataclass(frozen=True)
class ToyWorldConfig:
    """Parameters of the minimal deterministic M1 toy world."""

    grid_size: int = 8
    cell_pixels: int = 4
    trajectory_length: int = 12
    train_trajectories: int = 1024
    val_trajectories: int = 256
    train_seed_start: int = 1000
    val_seed_start: int = 9000

    @property
    def image_size(self) -> int:
        return self.grid_size * self.cell_pixels

    def train_seeds(self) -> tuple[int, ...]:
        return tuple(range(self.train_seed_start, self.train_seed_start + self.train_trajectories))

    def val_seeds(self) -> tuple[int, ...]:
        return tuple(range(self.val_seed_start, self.val_seed_start + self.val_trajectories))


DEFAULT_CONFIG = ToyWorldConfig()
