"""Fast contract checks for the M2.2c pixel-encoder JEPA baseline."""

from __future__ import annotations

import unittest

import torch

from .train_m2_2 import ActionStatePredictor
from .train_m2_2c_pixels import PixelEncoder


class M22cPixelContractTests(unittest.TestCase):
    def test_pixel_encoder_accepts_nhwc_64x64_and_outputs_unit_latent(self) -> None:
        torch.manual_seed(0)
        enc = PixelEncoder(latent_dim=16)
        x = torch.rand(3, 64, 64, 3)
        z = enc(x)
        self.assertEqual(tuple(z.shape), (3, 16))
        self.assertTrue(torch.allclose(z.norm(dim=-1), torch.ones(3), atol=1e-5))

    def test_encoder_and_predictor_shapes_and_actions_change_prediction(self) -> None:
        torch.manual_seed(1)
        enc = PixelEncoder(latent_dim=16)
        pred = ActionStatePredictor(latent_dim=16, action_dim=5, hidden=64)
        x = torch.rand(4, 64, 64, 3)
        z = enc(x)
        a = torch.zeros(4, 5)
        self.assertFalse(torch.allclose(pred(z, a), pred(z, a + 1.0)))


if __name__ == "__main__":
    unittest.main()
