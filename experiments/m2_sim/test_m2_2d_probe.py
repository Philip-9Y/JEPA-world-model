"""Checks for the frozen linear physical probe (M2.2d)."""

from __future__ import annotations

import unittest

import numpy as np

from .probe_m2_2d import fit_ridge, metrics


class M22dProbeContractTests(unittest.TestCase):
    def test_ridge_recovers_known_linear_map(self) -> None:
        rng = np.random.default_rng(0)
        z = rng.normal(size=(300, 6))
        w = rng.normal(size=(6, 3))
        b = np.array([1.0, -2.0, 0.5])
        y = z @ w + b
        pred = fit_ridge(z, y, alpha=1e-6)
        self.assertLess(np.abs(pred(z[:8]) - y[:8]).max(), 1e-4)

    def test_metrics_perfect_and_error(self) -> None:
        y = np.array([[0.0] * 8, [1.0] * 8, [2.0] * 8])
        perfect = metrics(y, y.copy())
        self.assertEqual(perfect["rmse_native"], [0.0] * 8)
        self.assertEqual(perfect["r2"], [1.0] * 8)
        shifted = metrics(y, y + 1.0)
        self.assertTrue(all(abs(a - 1.0) < 1e-12 for a in shifted["rmse_native"]))


if __name__ == "__main__":
    unittest.main()
