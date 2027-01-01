"""Tests for M2.10 frozen-Latent value head and real JEPA-assisted loop."""

from __future__ import annotations

import json
import unittest

from .reach_baseline import ROOT
from .train_m2_10_jepa_value import JepaGoalValueNet


class M210JepaAssistedTests(unittest.TestCase):
    def test_value_head_param_count_5313(self):
        self.assertEqual(sum(p.numel() for p in JepaGoalValueNet(16, 64).parameters()), 5313)

    def test_value_head_validation_metrics(self):
        p = ROOT / "reports/m2_10_value_results.json"
        if not p.exists(): self.skipTest("value results absent")
        d = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(d["params"], 5313); self.assertEqual((d["train_n"], d["val_n"]), (17280, 5760)); self.assertTrue(d["jepa_weights_frozen"])
        self.assertAlmostEqual(d["mean_val_accuracy"], 0.9871527778, places=6); self.assertAlmostEqual(d["mean_val_roc_auc"], 0.9992369024, places=6)
        self.assertEqual(len(d["results"]), 3)

    def test_jepa_assisted_real_loops_success_and_effect(self):
        hp = ROOT / "reports/m2_10_jepa_assisted_heldout_results.json"; sp = ROOT / "reports/m2_10_jepa_assisted_seen_results.json"
        if not hp.exists() or not sp.exists(): self.skipTest("assisted results absent")
        h = json.loads(hp.read_text(encoding="utf-8")); s = json.loads(sp.read_text(encoding="utf-8"))
        self.assertEqual((h["successes"], h["num_runs"]), (12, 12)); self.assertEqual((s["successes"], s["num_runs"]), (9, 9))
        self.assertEqual(h["jepa_changed_decisions_total"], 1); self.assertEqual(s["jepa_changed_decisions_total"], 2)
        self.assertEqual(h["total_decisions"], 316); self.assertEqual(s["total_decisions"], 233)
        self.assertEqual(sum(r["success"] for r in h["results"]), 12)
        self.assertTrue(any(t["changed_by_jepa_value"] and t["gate_choice"] == "hover" and t["chosen"] == "lift" for r in h["results"] for t in r["trace"]))
        self.assertAlmostEqual(h["mean_decisions"], 316 / 12, places=6); self.assertAlmostEqual(s["mean_decisions"], 233 / 9, places=6)


if __name__ == "__main__":
    unittest.main()
