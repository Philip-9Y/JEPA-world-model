"""Contract tests for the M1.2 encoder, predictor and normalized loss."""

from __future__ import annotations

import unittest

import torch

from .models import Encoder, LatentDynamicsModel, Predictor, normalized_mse, variance_regularizer


class ModelContractTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.batch = 4

    def test_encoder_output_shape(self) -> None:
        encoder = Encoder(latent_dim=16, hidden_dim=64)
        obs = torch.rand(self.batch, 1, 32, 32)
        latent = encoder(obs)
        self.assertEqual(latent.shape, (self.batch, 16))
        self.assertTrue(torch.isfinite(latent).all())

    def test_predictor_output_shape_and_action_effect(self) -> None:
        predictor = Predictor(latent_dim=16, hidden_dim=64)
        latent = torch.randn(self.batch, 16)
        up = torch.zeros(self.batch, dtype=torch.long)
        down = torch.ones(self.batch, dtype=torch.long)
        pred_up = predictor(latent, up)
        pred_down = predictor(latent, down)
        self.assertEqual(pred_up.shape, (self.batch, 16))
        self.assertFalse(torch.allclose(pred_up, pred_down))

    def test_ignore_action_mode_removes_action_dependence(self) -> None:
        torch.manual_seed(0)
        latent = torch.randn(self.batch, 16)
        up = torch.zeros(self.batch, dtype=torch.long)
        right = torch.full((self.batch,), 3, dtype=torch.long)
        normal = LatentDynamicsModel(latent_dim=16, hidden_dim=64)
        ignored = LatentDynamicsModel(latent_dim=16, hidden_dim=64, ignore_action=True)
        ignored.load_state_dict(normal.state_dict())  # identical weights; only the input convention changes
        self.assertFalse(torch.allclose(normal.predict(latent, up), normal.predict(latent, right)))
        self.assertTrue(torch.allclose(ignored.predict(latent, up), ignored.predict(latent, right)))
        self.assertEqual(normal.parameter_counts()["trainable"], ignored.parameter_counts()["trainable"])

    def test_unit_sphere_mode_normalizes_inputs_and_predictions(self) -> None:
        torch.manual_seed(0)
        latent = torch.randn(self.batch, 16) * 9.0
        actions = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        model = LatentDynamicsModel(latent_dim=16, hidden_dim=64, unit_sphere=True)
        output = model.predict(latent, actions)
        self.assertTrue(torch.allclose(output.norm(dim=-1), torch.ones(self.batch), atol=1e-5))
        self.assertTrue(torch.allclose(model.predict(latent, actions), model.predict(latent * 13.0, actions), atol=1e-5))
        self.assertFalse(torch.allclose(model.predict(latent, actions), model.predict(latent, actions.flip(0))))

    def test_normalized_mse_known_values(self) -> None:
        first = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        self.assertAlmostEqual(float(normalized_mse(first, first)), 0.0, places=6)
        self.assertAlmostEqual(float(normalized_mse(first, -first)), 4.0, places=6)
        self.assertAlmostEqual(float(normalized_mse(first, first * 5.0)), 0.0, places=6)

    def test_variance_regularizer_zero_for_spread_latents(self) -> None:
        spread = torch.randn(1024, 16) * 2.0  # per-dimension std is about 2, above the target of 1
        collapsed = torch.zeros(1024, 16)
        self.assertAlmostEqual(float(variance_regularizer(spread)), 0.0, places=6)
        self.assertAlmostEqual(float(variance_regularizer(collapsed)), 1.0, places=6)

    def test_target_encoder_is_frozen_and_ema_updates_it(self) -> None:
        model = LatentDynamicsModel(latent_dim=8, hidden_dim=16, ema_decay=0.5, use_ema=True)
        self.assertTrue(all(not parameter.requires_grad for parameter in model.target_encoder.parameters()))
        self.assertEqual(len(model.trainable_parameters()), len(list(model.online_encoder.parameters())) + len(list(model.predictor.parameters())))
        first_target_before = model.target_encoder.convs[0].weight.detach().clone()
        with torch.no_grad():
            model.online_encoder.convs[0].weight.add_(0.25)
        # EMA update with decay 0.5 should land exactly halfway between old target and online.
        model.update_target()
        expected = first_target_before * 0.5 + model.online_encoder.convs[0].weight.detach() * 0.5
        self.assertTrue(torch.allclose(model.target_encoder.convs[0].weight, expected))

    def test_backward_reaches_online_encoder_and_predictor_only(self) -> None:
        model = LatentDynamicsModel(latent_dim=8, hidden_dim=16, ema_decay=0.99, use_ema=True)
        current = torch.rand(self.batch, 1, 32, 32)
        next_observation = torch.rand(self.batch, 1, 32, 32)
        actions = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        latent = model.encode_online(current)
        predicted = model.predict(latent, actions)
        target = model.encode_target(next_observation)
        loss = normalized_mse(predicted, target) + 0.3 * variance_regularizer(latent)
        model.zero_grad(set_to_none=True)
        loss.backward()
        self.assertIsNotNone(model.online_encoder.convs[0].weight.grad)
        self.assertIsNotNone(model.predictor.net[0].weight.grad)
        self.assertIsNone(model.target_encoder.convs[0].weight.grad)
        self.assertTrue(all(not p.requires_grad for p in model.target_encoder.parameters()))

    def test_parameter_counts_match_trainable_subset(self) -> None:
        model = LatentDynamicsModel(latent_dim=16, hidden_dim=64)
        counts = model.parameter_counts()
        self.assertEqual(counts["trainable"], counts["online_encoder"] + counts["predictor"])
        self.assertEqual(counts["target_encoder"], counts["online_encoder"])


if __name__ == "__main__":
    unittest.main()
