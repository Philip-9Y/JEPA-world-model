"""Minimal deterministic 2D toy world for M1.

One object sits on an 8x8 grid. An action moves it one cell; at a wall it
stays put. Each grid cell is rendered as a 4x4 block, producing a 32x32
uint8 image (values 0 or 255). There is no external simulator or dataset.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .config import ACTION_DELTAS, DEFAULT_CONFIG, NUM_ACTIONS, ToyWorldConfig

Position = tuple[int, int]


def _check_position(position: tuple[int, int], config: ToyWorldConfig) -> Position:
    if len(position) != 2:
        raise ValueError(f"position must have two entries (row, col), got {position!r}")
    row, col = int(position[0]), int(position[1])
    if not (0 <= row < config.grid_size and 0 <= col < config.grid_size):
        raise ValueError(f"position {(row, col)} is outside the {config.grid_size}x{config.grid_size} grid")
    return row, col


def advance_position(
    position: Iterable[int],
    action: int,
    config: ToyWorldConfig = DEFAULT_CONFIG,
) -> Position:
    """Apply one action. Moves are clipped at the walls (no wrap-around)."""
    row, col = _check_position(tuple(position), config)  # type: ignore[arg-type]
    action = int(action)
    if not 0 <= action < NUM_ACTIONS:
        raise ValueError(f"action must be in [0, {NUM_ACTIONS - 1}], got {action}")
    drow, dcol = ACTION_DELTAS[action]
    return min(max(row + drow, 0), config.grid_size - 1), min(max(col + dcol, 0), config.grid_size - 1)


def render_observation(position: Iterable[int], config: ToyWorldConfig = DEFAULT_CONFIG) -> np.ndarray:
    """Render an object position as a 32x32 uint8 grayscale frame."""
    row, col = _check_position(tuple(position), config)  # type: ignore[arg-type]
    observation = np.zeros((config.image_size, config.image_size), dtype=np.uint8)
    r0 = row * config.cell_pixels
    c0 = col * config.cell_pixels
    observation[r0 : r0 + config.cell_pixels, c0 : c0 + config.cell_pixels] = 255
    return observation


def rollout(
    start_position: Iterable[int],
    actions: Iterable[int],
    config: ToyWorldConfig = DEFAULT_CONFIG,
) -> dict[str, np.ndarray]:
    """Roll out an action sequence, returning every state and observation."""
    position = _check_position(tuple(start_position), config)  # type: ignore[arg-type]
    action_list = [int(a) for a in actions]
    positions = [position]
    observations = [render_observation(position, config)]
    for action in action_list:
        position = advance_position(position, action, config)
        positions.append(position)
        observations.append(render_observation(position, config))
    return {
        "positions": np.asarray(positions, dtype=np.int8),
        "observations": np.stack(observations, axis=0),
    }


def generate_split(seeds: Iterable[int], config: ToyWorldConfig = DEFAULT_CONFIG) -> dict[str, np.ndarray]:
    """Generate one deterministic set of trajectories from per-trajectory seeds."""
    seed_list = [int(seed) for seed in seeds]
    if len(set(seed_list)) != len(seed_list):
        raise ValueError("seeds must be unique within a split")

    n = len(seed_list)
    t = config.trajectory_length
    observations = np.empty((n, t + 1, config.image_size, config.image_size), dtype=np.uint8)
    actions = np.empty((n, t), dtype=np.int8)
    positions = np.empty((n, t + 1, 2), dtype=np.int8)
    seeds_array = np.asarray(seed_list, dtype=np.int64)

    for i, seed in enumerate(seed_list):
        rng = np.random.default_rng(seed)
        start_row, start_col = (int(value) for value in rng.integers(0, config.grid_size, size=2))
        action_sequence = rng.integers(0, NUM_ACTIONS, size=t, dtype=np.int8)
        result = rollout((start_row, start_col), action_sequence, config)
        observations[i] = result["observations"]
        positions[i] = result["positions"]
        actions[i] = action_sequence

    return {
        "observations": observations,
        "actions": actions,
        "positions": positions,
        "seeds": seeds_array,
    }


def generate_default_splits(config: ToyWorldConfig = DEFAULT_CONFIG) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Generate the frozen M1 train and validation splits."""
    train_seeds = config.train_seeds()
    val_seeds = config.val_seeds()
    if set(train_seeds) & set(val_seeds):
        raise ValueError("train and validation seed ranges overlap")
    return generate_split(train_seeds, config), generate_split(val_seeds, config)
