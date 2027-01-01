"""Tests that pin the M2.8 independent verification results."""

from __future__ import annotations

import json
import unittest

from .reach_baseline import ROOT


class M28VerificationTests(unittest.TestCase):
    def test_read_only_audit_all_checks_pass_and_split_isolated(self):
        p = ROOT / "reports/m2_8_independent_verification.json"
        if not p.exists():
            self.skipTest("verification json absent")
        a = json.loads(p.read_text(encoding="utf-8"))
        self.assertTrue(a["all_checks_passed"]); self.assertEqual(len(a["checks"]), 17); self.assertTrue(all(a["checks"].values()))
        ds = a["dataset"]
        self.assertEqual((ds["train_n"], ds["val_n"]), (17280, 5760))
        self.assertEqual((ds["train_source_seed_count"], ds["val_source_seed_count"]), (48, 16))
        self.assertEqual(ds["train_val_source_seed_intersection"], [])
        self.assertEqual(ds["rows_per_episode"], {"min": 360, "max": 360})
        self.assertEqual(ds["identical_state_overlap_train_val"], 0)
        self.assertTrue(ds["label_source_arrays_aligned"])
        for row in a["checkpoints"]:
            self.assertTrue(row["checkpoint_sha256_matches_results_json"])
            self.assertTrue(row["normalization_mean_matches_train_only"])
            self.assertTrue(row["normalization_std_matches_train_only"])
            self.assertTrue(all(row["saved_val_metrics_match_recomputed"].values()))

    def test_fresh_from_home_verification_loop_is_9_of_9_and_matches_formal(self):
        p = ROOT / "reports/m2_8_independent_verification_closed_loop_results.json"
        q = ROOT / "reports/m2_8_absolute_readiness_closed_loop_results.json"
        if not p.exists() or not q.exists():
            self.skipTest("formal/verification loop json absent")
        v = json.loads(p.read_text(encoding="utf-8")); f = json.loads(q.read_text(encoding="utf-8"))
        self.assertEqual((v["successes"], v["num_runs"]), (9, 9)); self.assertEqual(v["warm_start_steps"], 0); self.assertEqual(v["readiness_threshold"], 0.5)
        self.assertTrue(all(x["success"] and x["final"]["finger_cube_contacts"] >= 1 for x in v["results"]))
        self.assertAlmostEqual(v["mean_decisions"], 28.3333333333, places=5); self.assertAlmostEqual(v["mean_final_gain_cm"], 5.6784316067, places=4)
        key = lambda r: (r["readiness_seed"], r["target_seed"], r["success"], r["decisions"], r["final"]["finger_cube_contacts"])
        self.assertEqual([key(x) for x in v["results"]], [key(x) for x in f["results"]])


if __name__ == "__main__":
    unittest.main()
