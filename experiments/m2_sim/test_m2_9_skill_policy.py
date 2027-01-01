"""Tests for M2.9 learned 4-action policy: datasets, 5956-param net, held-out loop."""

from __future__ import annotations

import json
import unittest

import numpy as np

from .reach_baseline import ROOT
from .train_m2_9_skill_policy import SkillGateNet


class M29SkillPolicyTests(unittest.TestCase):
    def test_policy_dataset_counts_and_action_classes(self):
        p = ROOT / "experiments/m2_sim/data/m2_9_policy_bc_dataset.npz"
        if not p.exists():
            self.skipTest("local M2.9 dataset absent (gitignored)")
        d = np.load(p, allow_pickle=False)
        self.assertEqual(d["states"].shape, (988, 23)); self.assertEqual(len(d["actions"]), 988)
        tr = d["is_train"].astype(bool); self.assertEqual(int(tr.sum()), 653); self.assertEqual(int((~tr).sum()), 335)
        self.assertEqual(list(np.bincount(d["actions"][tr], minlength=4)), [251, 173, 71, 158])
        self.assertTrue(set(np.unique(d["target_seed"][tr])).issubset(set(range(8))))
        self.assertTrue(set(np.unique(d["target_seed"][~tr])).issubset({8, 9, 10, 11}))

    def test_skill_gate_net_param_count_5956(self):
        self.assertEqual(sum(p.numel() for p in SkillGateNet(23, 64, 4).parameters()), 5956)

    def test_m29_heldout_12_of_12_and_seen_9_of_9(self):
        p = ROOT / "reports/m2_9_learned_policy_heldout_results.json"; q = ROOT / "reports/m2_9_learned_policy_seen_results.json"
        if not p.exists() or not q.exists():
            self.skipTest("formal results absent")
        h = json.loads(p.read_text(encoding="utf-8")); s = json.loads(q.read_text(encoding="utf-8"))
        self.assertEqual((h["successes"], h["num_runs"]), (12, 12)); self.assertEqual((s["successes"], s["num_runs"]), (9, 9))
        self.assertEqual(sorted(h["target_seeds"]), [8, 9, 10, 11]); self.assertEqual(sorted(s["target_seeds"]), [0, 1, 2])
        self.assertTrue(all(x["success"] and x["final"]["finger_cube_contacts"] >= 1 for x in h["results"] + s["results"]))
        self.assertAlmostEqual(h["mean_decisions"], 26.75, places=5); self.assertAlmostEqual(h["mean_final_gain_cm"], 6.2182135473, places=5)


if __name__ == "__main__":
    unittest.main()
