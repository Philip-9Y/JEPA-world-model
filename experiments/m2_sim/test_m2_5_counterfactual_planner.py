"""Tests for the M2.5 counterfactual branch dataset and fixed greedy JEPA baseline."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from .plan_m2_5_jepa_from_home import fit_decoder, load_model, run_episode
from .reach_baseline import ROOT


class M25CounterfactualTests(unittest.TestCase):
    def test_counterfactual_branch_dataset_counts(self):
        path = ROOT / "experiments/m2_sim/data/m2_5_counterfactual_transitions.npz"
        if not path.exists():
            self.skipTest("local counterfactual branch data absent (gitignored)")
        raw = np.load(path, allow_pickle=False)
        self.assertEqual(len(raw["states"]), 23040)
        self.assertEqual(int(raw["is_train"].sum()), 17280)
        self.assertEqual(int((~raw["is_train"]).sum()), 5760)
        for i in range(4):
            self.assertEqual(int((raw["action_index"] == i).sum()), 5760)
        self.assertEqual(tuple(raw["states"].shape), (23040, 23))
        self.assertEqual(tuple(raw["next_states"].shape), (23040, 23))

    def test_greedy_jepa_from_home_single_baseline_runs_full_horizon_and_fails(self):
        data = ROOT / "experiments/m2_sim/data/m2_5_counterfactual_transitions.npz"
        ckpt = ROOT / "experiments/m2_sim/runs/m2_5_counterfactual_state_jepa_seed0.pt"
        if not data.exists() or not ckpt.exists():
            self.skipTest("local M2.5 data/checkpoint absent (gitignored)")
        torch.set_num_threads(4)
        device = torch.device("cpu")
        raw = np.load(data, allow_pickle=False)
        mod = load_model(0, device)
        ridge = fit_decoder(mod, raw, device)
        run = run_episode(0, 0, mod, ridge, device)
        # This is the documented simple-greedy failure baseline. The test guards
        # that it really runs from home for 90 decisions with no clock/policy.
        self.assertEqual(run["decisions"], 90)
        self.assertFalse(run["success"])
        self.assertEqual(run["choice_counts"]["lift"], 90)
        self.assertEqual(run["total_physics_steps"], 2250)


if __name__ == "__main__":
    unittest.main()
