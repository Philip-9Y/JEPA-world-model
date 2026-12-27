"""Focused tests for the M2.3 state-MPC pilot (candidate construction + one real rollout)."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import torch

from .grasp_baseline import FINGER_CLOSE, LIFT_HIGH, LIFT_GRASP, LIFT_RAISED
from .plan_m2_3 import candidate_controls, fit_qpos_decoder, load_state_model, run_episode
from .reach_baseline import ROOT


class M23PlanningTests(unittest.TestCase):
    def test_candidate_controls_are_the_four_expected_servo_targets(self):
        q1, q2 = -0.4, 1.6
        c = candidate_controls(q1, q2)
        self.assertEqual(c.shape, (4, 5))
        self.assertEqual(c[0].tolist(), [q1, q2, LIFT_HIGH, 0.0, 0.0])
        self.assertEqual(c[1].tolist(), [q1, q2, LIFT_GRASP, 0.0, 0.0])
        self.assertEqual(c[2].tolist(), [q1, q2, LIFT_GRASP, FINGER_CLOSE, FINGER_CLOSE])
        self.assertEqual(c[3].tolist(), [q1, q2, LIFT_RAISED, FINGER_CLOSE, FINGER_CLOSE])

    def test_single_real_closed_loop_rollout_reaches_actual_success(self):
        raw_path = ROOT / "experiments/m2_sim/data/m2_2_trajectories.npz"
        ckpt = ROOT / "experiments/m2_sim/runs/m2_2_state_jepa_seed0.pt"
        if not raw_path.exists() or not ckpt.exists():
            self.skipTest("local training data/checkpoint absent (gitignored)")
        torch.set_num_threads(4)
        device = torch.device("cpu")
        raw = np.load(raw_path, allow_pickle=False)
        obs = raw["obs"].astype(np.float32)
        import json
        meta = json.loads((ROOT / "reports/m2_2_dataset.json").read_text(encoding="utf-8"))
        train_seeds = set(meta["train_seeds"])
        train_mask = np.repeat(np.array([int(s) in train_seeds for s in raw["seeds"]]), obs.shape[1] - 1)
        model = load_state_model(0, device)
        ridge = fit_qpos_decoder(model, obs, train_mask)
        run = run_episode(0, 0, model, ridge, device)
        self.assertTrue(run["success"])
        self.assertGreaterEqual(run["final"]["cube_z_gain_m"], 0.05)
        self.assertLessEqual(run["final"]["final_xy_error_m"], 0.05)
        self.assertGreaterEqual(run["final"]["finger_cube_contacts"], 1)
        self.assertGreater(run["chosen_counts"]["lift"], 0)
        self.assertEqual(run["model_decisions"], len(run["decisions"]))
        self.assertEqual(run["total_physics_steps"], 1100 + 25 * run["model_decisions"])

    def test_posthoc_sticky_margin_prevents_near_tie_drop_in_full_horizon(self):
        raw_path = ROOT / "experiments/m2_sim/data/m2_2_trajectories.npz"
        ckpt = ROOT / "experiments/m2_sim/runs/m2_2_state_jepa_seed2.pt"
        if not raw_path.exists() or not ckpt.exists():
            self.skipTest("local training data/checkpoint absent (gitignored)")
        torch.set_num_threads(4)
        device = torch.device("cpu")
        raw = np.load(raw_path, allow_pickle=False)
        obs = raw["obs"].astype(np.float32)
        import json
        meta = json.loads((ROOT / "reports/m2_2_dataset.json").read_text(encoding="utf-8"))
        train_seeds = set(meta["train_seeds"])
        train_mask = np.repeat(np.array([int(s) in train_seeds for s in raw["seeds"]]), obs.shape[1] - 1)
        model = load_state_model(2, device)
        ridge = fit_qpos_decoder(model, obs, train_mask)
        run = run_episode(2, 1, model, ridge, device, stop_on_success=False, switch_margin_cm=0.2)
        self.assertTrue(run["success"])
        self.assertEqual(run["model_decisions"], 46)
        self.assertGreaterEqual(run["final"]["cube_z_gain_m"], 0.05)
        self.assertGreaterEqual(run["final"]["finger_cube_contacts"], 1)
        self.assertTrue(any(d["hysteresis_kept"] for d in run["decisions"]))


if __name__ == "__main__":
    unittest.main()
