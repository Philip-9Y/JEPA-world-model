"""Fast contract checks for M2.2 data/model shapes and action conditioning."""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np
import torch

from .train_m2_2 import ActionStatePredictor, StateEncoder
from .reach_baseline import ROOT


class M22DynamicsContractTests(unittest.TestCase):
    def test_encoder_and_predictor_shapes_and_unit_norm(self) -> None:
        torch.manual_seed(0)
        encoder = StateEncoder(23, latent_dim=16, hidden=64)
        predictor = ActionStatePredictor(latent_dim=16, action_dim=5, hidden=64)
        states = torch.randn(12, 23)
        actions = torch.randn(12, 5)
        z = encoder(states)
        zp = predictor(z, actions)
        self.assertEqual(tuple(z.shape), (12, 16))
        self.assertEqual(tuple(zp.shape), (12, 16))
        self.assertTrue(torch.allclose(z.norm(dim=-1), torch.ones(12), atol=1e-5))
        self.assertTrue(torch.allclose(zp.norm(dim=-1), torch.ones(12), atol=1e-5))
        zp_other = predictor(z, actions + 1.0)
        self.assertFalse(torch.allclose(zp, zp_other))

    def test_collected_dataset_shapes_and_split(self) -> None:
        path = ROOT / "experiments" / "m2_sim" / "data" / "m2_2_trajectories.npz"
        if not path.exists():
            self.skipTest("local M2.2 dataset not collected in this checkout")
        d = np.load(path)
        self.assertEqual(d["obs"].shape, (64, 91, 23))
        self.assertEqual(d["actions"].shape, (64, 90, 5))
        self.assertEqual(d["images"].shape[1:], (91, 64, 64, 3))
        self.assertEqual(d["images"].dtype, np.uint8)
        self.assertTrue(np.isfinite(d["obs"]).all())
        train = set(range(1000, 1048))
        val = set(range(2000, 2016))
        seen = set(int(s) for s in d["seeds"])
        self.assertEqual(seen, train | val)
        self.assertFalse(train & val)
        self.assertEqual(int(d["success"].sum()), 55)


if __name__ == "__main__":
    unittest.main()
