"""Minimal action-conditioned latent world model for M1.2.

The model predicts the next observation's representation:

    z_t = online_encoder(o_t)
    z_hat_{t+1} = predictor(z_t, action_t)
    z^+_{t+1} = target_encoder(o_{t+1})   # no gradient through this path
    loss = || normalize(z_hat_{t+1}) - normalize(z^+_{t+1}) ||^2

The target encoder is an exponential moving average (EMA) copy of the online
encoder by default. Keeping the target away from the gradient path is the
minimal JEPA-style asymmetry used in this first experiment.
"""

from __future__ import annotations

import copy

import torch
from torch import nn
from torch.nn import functional as F

from .config import NUM_ACTIONS


class Encoder(nn.Module):
    """Small convolutional encoder: [B, 1, 32, 32] -> [B, latent_dim]."""

    def __init__(self, latent_dim: int = 16, hidden_dim: int = 64) -> None:
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),  # 32 -> 16
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # 16 -> 8
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return self.head(self.convs(observation))


class Predictor(nn.Module):
    """Conditional latent transition model: (z_t, a_t) -> predicted z_{t+1}."""

    def __init__(self, latent_dim: int = 16, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + NUM_ACTIONS, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, latent: torch.Tensor, actions: torch.Tensor, ignore_action: bool = False) -> torch.Tensor:
        if ignore_action:
            action_one_hot = torch.zeros(
                (latent.shape[0], NUM_ACTIONS), dtype=latent.dtype, device=latent.device
            )
        else:
            action_one_hot = F.one_hot(actions.long(), num_classes=NUM_ACTIONS).to(dtype=latent.dtype)
        return self.net(torch.cat([latent, action_one_hot], dim=-1))


def normalized_mse(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared Euclidean distance between L2-normalized latent vectors.

    Unit vectors satisfy ||u-v||^2 = 2 - 2*cos(u,v), so this is in [0, 4].
    It is the primary metric frozen in the M1 protocol.
    """
    predicted_unit = F.normalize(predicted, dim=-1)
    target_unit = F.normalize(target, dim=-1)
    return (predicted_unit - target_unit).pow(2).sum(dim=-1).mean()


def variance_regularizer(latent: torch.Tensor) -> torch.Tensor:
    """Hinge penalty pushing per-dimension representation std toward at least 1.

    This is an optional anti-collapse term. With weight 0 the training objective
    is exactly the pre-registered normalized latent MSE.
    """
    std = latent.std(dim=0, unbiased=False)
    return F.relu(1.0 - std).mean()


class LatentDynamicsModel(nn.Module):
    """Online encoder + predictor + target encoder (EMA, no gradients)."""

    def __init__(
        self,
        latent_dim: int = 16,
        hidden_dim: int = 64,
        ema_decay: float = 0.99,
        use_ema: bool = True,
        ignore_action: bool = False,
        unit_sphere: bool = False,
    ) -> None:
        super().__init__()
        if not 0.0 <= ema_decay < 1.0:
            raise ValueError("ema_decay must be in [0, 1)")
        self.online_encoder = Encoder(latent_dim=latent_dim, hidden_dim=hidden_dim)
        self.target_encoder = copy.deepcopy(self.online_encoder)
        for parameter in self.target_encoder.parameters():
            parameter.requires_grad_(False)
        self.predictor = Predictor(latent_dim=latent_dim, hidden_dim=hidden_dim)
        self.latent_dim = latent_dim
        self.ema_decay = float(ema_decay)
        self.use_ema = bool(use_ema)
        self.ignore_action = bool(ignore_action)
        self.unit_sphere = bool(unit_sphere)

    def encode_online(self, observation: torch.Tensor) -> torch.Tensor:
        return self.online_encoder(observation)

    @torch.no_grad()
    def encode_target(self, observation: torch.Tensor) -> torch.Tensor:
        return self.target_encoder(observation)

    def predict(self, current_latent: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        latent = F.normalize(current_latent, dim=-1) if self.unit_sphere else current_latent
        predicted = self.predictor(latent, actions, ignore_action=self.ignore_action)
        return F.normalize(predicted, dim=-1) if self.unit_sphere else predicted

    @torch.no_grad()
    def update_target(self) -> None:
        """EMA update: target = decay * target + (1 - decay) * online."""
        if not self.use_ema:
            return
        for target_parameter, online_parameter in zip(
            self.target_encoder.parameters(), self.online_encoder.parameters()
        ):
            target_parameter.mul_(self.ema_decay).add_(online_parameter.detach(), alpha=1.0 - self.ema_decay)

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [parameter for parameter in self.parameters() if parameter.requires_grad]

    def parameter_counts(self) -> dict[str, int]:
        return {
            "online_encoder": sum(p.numel() for p in self.online_encoder.parameters()),
            "target_encoder": sum(p.numel() for p in self.target_encoder.parameters()),
            "predictor": sum(p.numel() for p in self.predictor.parameters()),
            "trainable": sum(p.numel() for p in self.trainable_parameters()),
        }
