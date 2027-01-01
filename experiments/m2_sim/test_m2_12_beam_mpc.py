"""Tests for M2.12 latent action prior + real multi-step beam MPC."""
from __future__ import annotations
import json, unittest
from .reach_baseline import ROOT


class M212BeamMpcTests(unittest.TestCase):
    def test_latent_action_prior(self):
        p = ROOT / "reports/m2_12_latent_action_results.json"
        if not p.exists(): self.skipTest("M2.12 prior results absent")
        d = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual((d["params"], d["train_n"], d["val_n"], len(d["results"])), (5508, 653, 335, 3))
        self.assertTrue(d["accept_macro_recall_ge_70pct"]); self.assertGreaterEqual(d["mean_macro_recall"], .70)
    def test_beam_mpc_real_loops(self):
        hp = ROOT / "reports/m2_12_beam_mpc_heldout_results.json"; sp = ROOT / "reports/m2_12_beam_mpc_seen_results.json"
        if not hp.exists() or not sp.exists(): self.skipTest("M2.12 beam results absent")
        h = json.loads(hp.read_text(encoding="utf-8")); s = json.loads(sp.read_text(encoding="utf-8"))
        self.assertEqual((h["successes"], h["num_runs"]), (12, 12)); self.assertEqual((s["successes"], s["num_runs"]), (9, 9))
        self.assertEqual((h["horizon"], h["beam"], h["lam_v"]), (3, 8, 1.0)); self.assertEqual((h["total_decisions"], s["total_decisions"]), (311, 175))
        self.assertEqual((h["changed_from_gate_total"], s["changed_from_gate_total"]), (4, 11))
        self.assertLess(h["mean_decisions"], 26.333); self.assertLess(s["mean_decisions"], 25.222)
        self.assertTrue(all(r["final"]["finger_cube_contacts"] >= 1 and r["final"]["cube_z_gain_m"] >= .05 for r in h["results"] + s["results"]))
        self.assertTrue(any(x["changed_from_gate"] for r in s["results"] for x in r["trace"]))


if __name__ == "__main__": unittest.main()
