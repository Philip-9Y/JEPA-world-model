"""Fast contract tests for the M1 toy world and data generator."""

from __future__ import annotations

import unittest

import numpy as np

from .config import ACTION_NAMES, DEFAULT_CONFIG, NUM_ACTIONS
from .generate_data import _trajectory_signatures
from .toy_world import advance_position, generate_split, render_observation, rollout


class ToyWorldContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = DEFAULT_CONFIG

    def test_frozen_config_values(self) -> None:
        self.assertEqual(self.cfg.grid_size, 8)
        self.assertEqual(self.cfg.cell_pixels, 4)
        self.assertEqual(self.cfg.image_size, 32)
        self.assertEqual(self.cfg.trajectory_length, 12)
        self.assertEqual(self.cfg.train_trajectories, 1024)
        self.assertEqual(self.cfg.val_trajectories, 256)
        self.assertEqual(NUM_ACTIONS, 4)
        self.assertEqual(ACTION_NAMES, ("up", "down", "left", "right"))

    def test_each_action_from_center(self) -> None:
        expected = [(2, 3), (4, 3), (3, 2), (3, 4)]
        for action, target in enumerate(expected):
            with self.subTest(action=ACTION_NAMES[action]):
                self.assertEqual(advance_position((3, 3), action), target)

    def test_walls_clip_not_wrap(self) -> None:
        self.assertEqual(advance_position((0, 0), 0), (0, 0))  # up at top
        self.assertEqual(advance_position((0, 0), 2), (0, 0))  # left at left
        self.assertEqual(advance_position((0, 0), 3), (0, 1))  # right is free
        self.assertEqual(advance_position((0, 0), 1), (1, 0))  # down is free
        self.assertEqual(advance_position((7, 7), 1), (7, 7))  # down at bottom
        self.assertEqual(advance_position((7, 7), 3), (7, 7))  # right at right
        self.assertEqual(advance_position((7, 7), 0), (6, 7))
        self.assertEqual(advance_position((7, 7), 2), (7, 6))

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            advance_position((-1, 0), 0)
        with self.assertRaises(ValueError):
            advance_position((0, 0), 4)
        with self.assertRaises(ValueError):
            render_observation((8, 0))

    def test_render_observation_shape_and_values(self) -> None:
        observation = render_observation((2, 5))
        self.assertEqual(observation.shape, (32, 32))
        self.assertEqual(observation.dtype, np.uint8)
        self.assertEqual(np.unique(observation).tolist(), [0, 255])
        self.assertEqual(int(np.count_nonzero(observation)), 16)
        rows, cols = np.nonzero(observation)
        self.assertEqual((int(rows.min()), int(rows.max())), (8, 11))
        self.assertEqual((int(cols.min()), int(cols.max())), (20, 23))

    def test_rollout_obeys_dynamics_and_shapes(self) -> None:
        actions = [0, 1, 2, 3, 3, 1, 0, 2]
        result = rollout((7, 0), actions)
        self.assertEqual(result["positions"].shape, (len(actions) + 1, 2))
        self.assertEqual(result["observations"].shape, (len(actions) + 1, 32, 32))
        for step, action in enumerate(actions):
            self.assertEqual(
                tuple(int(v) for v in result["positions"][step + 1]),
                advance_position(tuple(int(v) for v in result["positions"][step]), action),
            )

    def test_generated_observations_match_positions(self) -> None:
        split = generate_split(range(1000, 1016), self.cfg)
        for i in range(split["observations"].shape[0]):
            for step in range(split["observations"].shape[1]):
                row, col = (int(v) for v in split["positions"][i, step])
                rows, cols = np.nonzero(split["observations"][i, step])
                self.assertEqual((int(rows.min()), int(rows.max())), (row * 4, row * 4 + 3))
                self.assertEqual((int(cols.min()), int(cols.max())), (col * 4, col * 4 + 3))

    def test_same_seed_is_reproducible_and_seeds_differ(self) -> None:
        first = generate_split([123], self.cfg)
        again = generate_split([123], self.cfg)
        other = generate_split([124], self.cfg)
        for name in ("observations", "actions", "positions", "seeds"):
            self.assertTrue(np.array_equal(first[name], again[name]))
        self.assertFalse(np.array_equal(first["actions"], other["actions"]))

    def test_default_split_sizes_and_disjoint_seeds(self) -> None:
        train_seeds = self.cfg.train_seeds()
        val_seeds = self.cfg.val_seeds()
        self.assertEqual(len(train_seeds), self.cfg.train_trajectories)
        self.assertEqual(len(val_seeds), self.cfg.val_trajectories)
        self.assertTrue(set(train_seeds).isdisjoint(val_seeds))
        self.assertEqual(len(set(train_seeds)), len(train_seeds))
        self.assertEqual(len(set(val_seeds)), len(val_seeds))

    def test_generated_actions_cover_all_four_directions(self) -> None:
        split = generate_split(range(1000, 1032), self.cfg)
        self.assertEqual(set(np.unique(split["actions"]).tolist()), {0, 1, 2, 3})
        self.assertTrue(np.all((split["actions"] >= 0) & (split["actions"] < 4)))
        self.assertTrue(np.all((split["positions"] >= 0) & (split["positions"] < 8)))

    def test_trajectory_signatures_align_with_trajectories(self) -> None:
        split = generate_split(range(1000, 1016), self.cfg)
        signatures = _trajectory_signatures(split)
        self.assertEqual(len(signatures), 16)
        first = (int(split["positions"][0, 0, 0]), int(split["positions"][0, 0, 1]), split["actions"][0].tobytes())
        self.assertIn(first, signatures)


if __name__ == "__main__":
    unittest.main()
