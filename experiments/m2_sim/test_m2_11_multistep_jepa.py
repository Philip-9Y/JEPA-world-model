"""Tests for M2.11 multi-step predictor fine-tune and JEPA-assisted loops."""

from __future__ import annotations

import json
import unittest

from .reach_baseline import ROOT


class M211MultistepTests(unittest.TestCase):
    def test_multistep_training_results_and_tradeoff(self):
        p = ROOT / "reports/m2_11_multistep_results.json"
        if not p.exists(): self.skipTest("M2.11 results absent")
        d = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(d["predictor_params"], 4880); self.assertTrue(d["encoders_frozen"]); self.assertEqual(len(d["results"]), 3)
        self.assertTrue(d["all_horizons_gt1_improved_all_seeds"]); self.assertFalse(d["one_step_not_degraded_gt_1p5x_all_seeds"]); self.assertTrue(d["all_one_step_better_than_persistence"])
        for row in d["results"]:
            for h in ["2", "3", "5", "8"]:
                self.assertLess(row["rollout"]["finetuned_m2_11"][h]["mean_nmse"], row["rollout"]["original_m2_5"][h]["mean_nmse"])
            self.assertEqual(row["checkpoint"].split("/")[-1], f"m2_5_counterfactual_state_jepa_seed{row['seed']}.pt")
            self.assertIn("m2_11_multistep_jepa", row["checkpoint"])

    def test_multistep_predictor_jepa_assisted_real_loops(self):
        hp = ROOT / "reports/m2_11_multistep_jepa_heldout_results.json"; sp = ROOT / "reports/m2_11_multistep_jepa_seen_results.json"
        if not hp.exists() or not sp.exists(): self.skipTest("M2.11 loop results absent")
        h = json.loads(hp.read_text(encoding="utf-8")); s = json.loads(sp.read_text(encoding="utf-8"))
        self.assertEqual((h["successes"], h["num_runs"], h["total_decisions"], h["jepa_changed_decisions_total"]), (12, 12, 316, 1))
        self.assertEqual((s["successes"], s["num_runs"], s["total_decisions"], s["jepa_changed_decisions_total"]), (9, 9, 227, 3))
        self.assertAlmostEqual(h["mean_decisions"], 316 / 12, places=6); self.assertAlmostEqual(s["mean_decisions"], 227 / 9, places=6)
        self.assertTrue(all(ch["gate_choice"] == "hover" and ch["chosen"] == "lift" for r in s["results"] for ch in r["trace"] if ch["changed_by_jepa_value"]))


if __name__ == "__main__":
    unittest.main()
