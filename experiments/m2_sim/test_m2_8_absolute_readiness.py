"""Tests for the M2.8 absolute-success readiness labels and 9/9 closed-loop result."""

from __future__ import annotations

import json
import unittest

import numpy as np

from .reach_baseline import ROOT


class M28AbsoluteReadinessTests(unittest.TestCase):
    def test_absolute_success_label_counts(self):
        p = ROOT / "experiments/m2_sim/data/m2_8_absolute_readiness_labels.npz"
        if not p.exists():
            self.skipTest("local M2.8 labels absent (gitignored)")
        z = np.load(p, allow_pickle=False); y = z["success"]; tr = z["is_train"]
        self.assertEqual(len(y), 23040)
        self.assertEqual(int(tr.sum()), 17280)
        self.assertEqual(int(y[tr].sum()), 7611)
        self.assertEqual(int(y[~tr].sum()), 2155)
        self.assertIn("max_abs_gain_m", z.files)

    def test_absolute_readiness_closed_loop_9_of_9(self):
        p = ROOT / "reports/m2_8_absolute_readiness_closed_loop_results.json"
        if not p.exists():
            self.skipTest("formal result absent")
        r = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(r["num_runs"], 9); self.assertEqual(r["successes"], 9)
        self.assertEqual(r["warm_start_steps"], 0); self.assertEqual(r["readiness_threshold"], 0.5)
        self.assertTrue(all(x["success"] and x["final"]["finger_cube_contacts"] >= 1 for x in r["results"]))
        self.assertAlmostEqual(r["mean_decisions"], 28.3333333333, places=5)
        self.assertAlmostEqual(r["mean_final_gain_cm"], 5.6784316067, places=4)


if __name__ == "__main__":
    unittest.main()
