"""Fast contract tests for the M2.0 planar-arm reach baseline."""

from __future__ import annotations

import math
import unittest

from .reach_baseline import THRESHOLD_M, SEEDS, forward_kinematics, inverse_kinematics, run_seed, target_for_seed


class M20ReachContractTests(unittest.TestCase):
    def test_seeded_targets_are_inside_reach_and_distinct(self) -> None:
        targets = [target_for_seed(seed) for seed in SEEDS]
        self.assertEqual(len(set(round(x, 8) for x, _ in targets)), len(targets))
        for x, y in targets:
            self.assertGreaterEqual(math.hypot(x, y), 0.48)
            self.assertLessEqual(math.hypot(x, y), 0.78)

    def test_analytic_ik_matches_forward_kinematics_for_all_three_targets(self) -> None:
        for seed in SEEDS:
            tx, ty = target_for_seed(seed)
            q1, q2 = inverse_kinematics(tx, ty)
            x, y = forward_kinematics(q1, q2)
            self.assertLess(math.hypot(x - tx, y - ty), 1e-9)

    def test_scripted_ik_servo_reaches_all_three_seeded_targets(self) -> None:
        for seed in SEEDS:
            result = run_seed(seed, image_path=None)
            self.assertTrue(result["success"], result)
            self.assertLessEqual(result["final_error_m"], THRESHOLD_M)

    def test_seed_reproducibility(self) -> None:
        a = run_seed(1, image_path=None)
        b = run_seed(1, image_path=None)
        self.assertAlmostEqual(a["final_error_m"], b["final_error_m"], places=10)
        self.assertEqual(a["target_xy_m"], b["target_xy_m"])


if __name__ == "__main__":
    unittest.main()
