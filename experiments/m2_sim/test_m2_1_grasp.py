"""Contract tests for the M2.1 scripted pick-and-lift baseline."""

from __future__ import annotations

import unittest

from .grasp_baseline import build_grasp_xml, run_grasp_seed


class M21GraspContractTests(unittest.TestCase):
    def test_scene_contains_cube_freejoint_and_two_finger_joints(self) -> None:
        xml, meta = build_grasp_xml(0)
        self.assertIn('name="cube"', xml)
        self.assertIn('name="cube_free"', xml)
        self.assertIn('name="finger_left_joint"', xml)
        self.assertIn('name="finger_right_joint"', xml)
        self.assertIn('name="lift"', xml)
        self.assertEqual(len(meta["ik_q_rad"]), 2)

    def test_seed0_scripted_grasp_lifts_cube_with_contacts(self) -> None:
        row = run_grasp_seed(0)
        self.assertTrue(row["success"], row)
        self.assertGreaterEqual(row["cube_lift_gain_m"], 0.05)
        self.assertGreaterEqual(row["finger_cube_contacts_final"], 1)

    def test_same_seed_is_reproducible(self) -> None:
        a = run_grasp_seed(0)
        b = run_grasp_seed(0)
        self.assertAlmostEqual(a["cube_lift_gain_m"], b["cube_lift_gain_m"], places=10)
        self.assertEqual(a["success"], b["success"])


if __name__ == "__main__":
    unittest.main()
