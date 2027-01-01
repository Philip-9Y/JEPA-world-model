"""Tests for M2.15 dual-mode predictor routing in real beam MPC."""
from __future__ import annotations
import json, unittest
from .reach_baseline import ROOT


class M215DualModeTests(unittest.TestCase):
    def test_dual_mode_routing_and_real_loops(self):
        hp = ROOT / "reports/m2_15_dual_mode_beam_mpc_heldout_results.json"; sp = ROOT / "reports/m2_15_dual_mode_beam_mpc_seen_results.json"
        if not hp.exists() or not sp.exists(): self.skipTest("M2.15 dual-mode results absent")
        h = json.loads(hp.read_text(encoding="utf-8")); s = json.loads(sp.read_text(encoding="utf-8"))
        self.assertEqual(h["stage"], "M2.15"); self.assertIn("depth0", h["mode_routing"]); self.assertTrue(h["one_step_dir"])
        self.assertEqual((h["successes"], h["num_runs"], h["total_decisions"]), (12, 12, 321))
        self.assertEqual((s["successes"], s["num_runs"], s["total_decisions"]), (9, 9, 215))
        self.assertEqual((h["changed_from_gate_total"], s["changed_from_gate_total"]), (3, 5))
        self.assertGreater(h["total_decisions"] + s["total_decisions"], 486)


if __name__ == "__main__": unittest.main()
