"""Tests for M2.4 clocked behavior-cloning policy and its real from-home roll-out."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from .plan_m2_4_skill_policy import load_policy, run_episode
from .reach_baseline import ROOT
from .train_m2_4_skill_policy import CLASS_NAMES, build_dataset


class M24SkillPolicyTests(unittest.TestCase):
    def test_dataset_shapes_clock_and_labels(self):
        raw_path = ROOT / "experiments/m2_sim/data/m2_2_trajectories.npz"
        if not raw_path.exists():
            self.skipTest("local training data absent (gitignored)")
        raw = np.load(raw_path, allow_pickle=False)
        ds = build_dataset(raw)
        self.assertEqual(tuple(ds["X"].shape), (5760, 24))
        self.assertEqual(int(ds["train_mask"].sum()), 4320)
        self.assertEqual(int((~ds["train_mask"]).sum()), 1440)
        # clock is decision index / 90, repeated for every episode
        np.testing.assert_allclose(ds["X"][:90, 23].numpy(), np.arange(90) / 90.0, rtol=1e-5)
        labels = ds["y"][:90].numpy()
        counts = {name: int((labels == i).sum()) for i, name in enumerate(CLASS_NAMES)}
        self.assertEqual(counts, {"hover": 26, "descend": 18, "close": 14, "lift": 32})

    def test_policy_from_home_real_success(self):
        raw_path = ROOT / "experiments/m2_sim/data/m2_2_trajectories.npz"
        ckpt = ROOT / "experiments/m2_sim/runs/m2_4_clock_skill_policy_seed0.pt"
        if not raw_path.exists() or not ckpt.exists():
            self.skipTest("local training data/checkpoint absent (gitignored)")
        torch.set_num_threads(4)
        policy, mean, std = load_policy(0)
        run = run_episode(0, 0, policy, mean, std)
        self.assertTrue(run["success"])
        self.assertEqual(run["warm_start_steps"], 0)
        self.assertEqual(run["decisions"], len(run["trace"]))
        self.assertEqual(run["total_physics_steps"], 25 * run["decisions"])
        self.assertGreaterEqual(run["final"]["cube_z_gain_m"], 0.05)
        self.assertLessEqual(run["final"]["final_xy_error_m"], 0.05)
        self.assertGreaterEqual(run["final"]["finger_cube_contacts"], 1)
        self.assertEqual(run["trace"][0]["choice"], "hover")
        self.assertEqual(run["trace"][-1]["choice"], "lift")


if __name__ == "__main__":
    unittest.main()
