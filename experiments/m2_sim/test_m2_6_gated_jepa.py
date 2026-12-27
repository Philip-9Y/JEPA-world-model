"""Tests for M2.6 hand-written safety gates around JEPA scoring."""

from __future__ import annotations

import unittest

import numpy as np

from .plan_m2_6_gated_jepa import allowed_candidates


class M26GatedTests(unittest.TestCase):
    def test_allowed_candidates_table(self):
        qpos = np.zeros(12, dtype=np.float64)
        qpos[1] = 0.0
        qpos[2] = 0.036
        qpos[7], qpos[8], qpos[9], qpos[10], qpos[11] = 0.25, -0.9, 0.10, 0.0, 0.0
        target = (-0.24, 1.53)
        self.assertEqual(allowed_candidates(qpos, *target), [0, 1])  # not aligned: hover/descend
        qpos[7], qpos[8] = target
        self.assertEqual(allowed_candidates(qpos, *target), [1])  # aligned high open: descend
        qpos[9] = 0.02
        self.assertEqual(allowed_candidates(qpos, *target), [2, 3])  # low open: close/lift
        qpos[10] = qpos[11] = 0.02
        self.assertEqual(allowed_candidates(qpos, *target), [3])  # closed: lift only


if __name__ == "__main__":
    unittest.main()
