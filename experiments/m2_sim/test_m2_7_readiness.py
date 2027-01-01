"""Tests for M2.7 LiftReadinessNet labels and learned gate decision table."""

from __future__ import annotations

import unittest

import numpy as np

from .plan_m2_7_learned_readiness import decide
from .reach_baseline import ROOT


class M27ReadinessTests(unittest.TestCase):
    def test_learned_gate_decision_table(self):
        q = np.zeros(12, dtype=np.float64)
        q[10] = q[11] = 0.02  # closed
        self.assertEqual(decide(q, 0.0, 2.0, 0.8), ("lift", "closed_and_ready"))
        self.assertEqual(decide(q, 0.0, 2.0, 0.2), ("hover", "closed_not_ready_recover"))
        q[10] = q[11] = 0.0
        q[7], q[8], q[9] = 0.0, 2.0, 0.02  # low open, aligned
        self.assertEqual(decide(q, 0.0, 2.0, 0.9), ("lift", "low_open_and_ready"))
        self.assertEqual(decide(q, 0.0, 2.0, 0.1), ("close", "low_open_not_ready_close"))
        q[9] = 0.10  # high open aligned
        self.assertEqual(decide(q, 0.0, 2.0, 0.0), ("descend", "aligned_high"))
        q[7], q[8] = 0.25, -0.9  # not aligned
        self.assertEqual(decide(q, 0.0, 2.0, 0.0), ("hover", "not_aligned_hover"))

    def test_real_lift_readiness_labels_counts(self):
        p = ROOT / "experiments/m2_sim/data/m2_7_lift_readiness_labels.npz"
        if not p.exists():
            self.skipTest("local M2.7 labels absent (gitignored)")
        z = np.load(p, allow_pickle=False); y = z["success"]; tr = z["is_train"]
        self.assertEqual(len(y), 23040)
        self.assertEqual(int(tr.sum()), 17280)
        self.assertEqual(int(y[tr].sum()), 2860)
        self.assertEqual(int(y[~tr].sum()), 940)
        self.assertTrue(set(np.unique(z["lift_decisions"])).issubset({1, 2, 3}))

    def test_readiness_result_is_7_of_9_not_full_success(self):
        import json
        p = ROOT / "reports/m2_7_learned_readiness_closed_loop_results.json"
        if not p.exists():
            self.skipTest("formal result absent")
        r = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(r["num_runs"], 9)
        self.assertEqual(r["successes"], 7)
        self.assertEqual(r["warm_start_steps"], 0)
        self.assertEqual(r["readiness_threshold"], 0.5)


if __name__ == "__main__":
    unittest.main()
