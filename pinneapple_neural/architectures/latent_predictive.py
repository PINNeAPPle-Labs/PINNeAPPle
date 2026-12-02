"""Latent-predictive (JEPA-style) representation learning for time series.

What this is
------------
A joint-embedding predictive architecture learns a representation by predicting
the *embedding* of a future window instead of the future values themselves. An
online encoder reads the context window, an exponentially-averaged target encoder
reads the window that follows, and a small predictor maps one embedding onto the
other. The loss is in latent space, so the representation is not forced to spend
capacity on the unpredictable part of the signal (the turbulent part of a wind
trace, for instance), and no labels are needed.

The obvious failure mode of a joint-embedding method is collapse: both encoders
output the same constant vector and the latent loss goes to zero. Three things
prevent it here and are part of the contract:

1. the target encoder is an EMA of the online encoder and never receives
   gradients (:meth:`LatentPredictiveModel.update_target`);
2. a VICReg-style variance term pushes each latent coordinate's standard
   deviation towards ``variance_target``;
3. a covariance term penalises off-diagonal correlations, so the coordinates do
   not all encode the same direction.

Both regularisers are reported separately in :class:`LatentPredictiveOutput`, so a
downstream report can show whether a latent collapse was prevented by design or
merely did not happen.

What this is not
----------------
It is not a forecaster. :meth:`LatentPredictiveModel.encode` produces features;
any prediction is a head fitted on top of them, which is what keeps the
self-supervised stage honest -- it never sees the target variable.

Example
-------
::

    from pinneapple_neural.architectures.latent_predictive import (
        LatentPredictiveConfig, LatentPredictiveModel,
    )

    model = LatentPredictiveModel(LatentPredictiveConfig(latent_dim=32), in_dim=8)
    out = model(context=x_context, target=x_next)   # x: (B, L, F)
    out.loss.backward()
    model.update_target()
    z = model.encode(x_context)                     # (B, 32)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "LatentPredictiveConfig",
    "LatentPredictiveModel",
    "LatentPredictiveOutput",
    "TemporalEncoder",
]


@dataclass
class LatentPredictiveConfig:
    """Shape and loss weights of the latent-predictive model.

    ``ema`` is the decay of the target encoder: 0.99 means the target follows the
    online encoder over roughly a hundred steps, which is the regime in which the
    prediction task stays hard enough to be informative.
    """

    latent_dim: int = 64
    hidden_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.0
    ema: float = 0.99
    predictor_hidden: int = 128
    predictor_layers: int = 2
    variance_weight: float = 0.05
    variance_target: float = 1.0
    covariance_weight: float = 0.01
    normalize_latent: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def __post_init__(self) -> None:
        if not 0.0 <= self.ema < 1.0:
            raise ValueError(f"ema must be in [0, 1), got {self.ema}")
        if self.latent_dim < 2:
            raise ValueError("latent_dim must be at least 2 for the variance term to be defined")
        if self.num_layers < 1:
            raise ValueError("num_layers must be at least 1")


@dataclass
class LatentPredictiveOutput:
    """Everything the loss is made of, kept separate so it can be reported."""

    loss: torch.Tensor
    prediction_loss: torch.Tensor
    variance_loss: torch.Tensor
    covariance_loss: torch.Tensor
    predicted: torch.Tensor
    target: torch.Tensor

    def to_dict(self) -> dict[str, float]:
        return {
            name: float(value.detach())
            for name, value in (
                ("loss", self.loss),
                ("prediction_loss", self.prediction_loss),
                ("variance_loss", self.variance_loss),
                ("covariance_loss", self.covariance_loss),
            )
        }


class TemporalEncoder(nn.Module):
    """A sequence encoder: GRU over the window, then a projection to latent space."""

    def __init__(self, in_dim: int, config: LatentPredictiveConfig):
        super().__init__()
        self.gru = nn.GRU(
            input_size=int(in_dim),
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=float(config.dropout) if config.num_layers > 1 else 0.0,
        )
        self.projection = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.latent_dim),
        )
        self.normalize = bool(config.normalize_latent)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(f"expected (B, L, F) input, got shape {tuple(x.shape)}")
        _, hidden = self.gru(x)
        z = self.projection(hidden[-1])
        return F.normalize(z, dim=-1) if self.normalize else z


class LatentPredictiveModel(nn.Module):
    """Online/target encoders plus a predictor, with the VICReg guards.

    The model exposes :meth:`encode` (what a downstream head consumes) and
    :meth:`forward` (what the self-supervised loss consumes); the two are the same
    online encoder, so a head fitted on ``encode`` sees exactly the representation
    the predictor was trained against.
    """

    def __init__(self, config: LatentPredictiveConfig | None = None, *, in_dim: int = 1):
        super().__init__()
        self.config = config or LatentPredictiveConfig()
        self.online = TemporalEncoder(in_dim, self.config)
        self.target = TemporalEncoder(in_dim, self.config)
        self.target.load_state_dict(self.online.state_dict())
        for parameter in self.target.parameters():
            parameter.requires_grad_(False)

        layers: list[nn.Module] = []
        width = self.config.latent_dim
        for _ in range(max(1, self.config.predictor_layers)):
            layers += [nn.Linear(width, self.config.predictor_hidden), nn.SiLU()]
            width = self.config.predictor_hidden
        layers += [nn.Linear(width, self.config.latent_dim)]
        self.predictor = nn.Sequential(*layers)

    # -- representation ----------------------------------------------------
    def encode(self, context: torch.Tensor) -> torch.Tensor:
        """Online embedding of a context window, shape ``(B, latent_dim)``."""
        return self.online(context)

    @torch.no_grad()
    def encode_target(self, window: torch.Tensor) -> torch.Tensor:
        """Target-encoder embedding. Never differentiated."""
        return self.target(window)

    def update_target(self) -> None:
        """One EMA step of the target encoder towards the online one."""
        decay = self.config.ema
        with torch.no_grad():
            for target_param, online_param in zip(
                self.target.parameters(), self.online.parameters(), strict=False
            ):
                target_param.mul_(decay).add_(online_param.detach(), alpha=1.0 - decay)

    # -- loss --------------------------------------------------------------
    def forward(
        self, *, context: torch.Tensor, target: torch.Tensor | None = None
    ) -> LatentPredictiveOutput:
        """Latent prediction loss; ``target`` may be omitted to embed only."""
        z_context = self.encode(context)
        if target is None:
            predicted = self.predictor(z_context)
            zero = torch.zeros((), dtype=z_context.dtype, device=z_context.device)
            return LatentPredictiveOutput(
                loss=zero,
                prediction_loss=zero,
                variance_loss=zero,
                covariance_loss=zero,
                predicted=predicted,
                target=z_context.detach(),
            )

        with torch.no_grad():
            z_target = self.encode_target(target)
        predicted = self.predictor(z_context)
        prediction_loss = F.mse_loss(predicted, z_target)
        variance_loss = self._variance_term(z_context)
        covariance_loss = self._covariance_term(z_context)
        loss = (
            prediction_loss
            + self.config.variance_weight * variance_loss
            + self.config.covariance_weight * covariance_loss
        )
        return LatentPredictiveOutput(
            loss=loss,
            prediction_loss=prediction_loss,
            variance_loss=variance_loss,
            covariance_loss=covariance_loss,
            predicted=predicted,
            target=z_target,
        )

    def _variance_term(self, z: torch.Tensor) -> torch.Tensor:
        """Hinge on the per-coordinate standard deviation (VICReg, variance part).

        A collapsed embedding has zero variance in every coordinate and this term
        becomes exactly ``variance_target``; an embedding that uses its coordinates
        pays nothing.
        """
        if z.shape[0] < 2:
            return torch.zeros((), dtype=z.dtype, device=z.device)
        std = torch.sqrt(z.var(dim=0) + 1e-4)
        return torch.relu(self.config.variance_target - std).mean()

    def _covariance_term(self, z: torch.Tensor) -> torch.Tensor:
        """Off-diagonal covariance penalty (VICReg, covariance part)."""
        if z.shape[0] < 2:
            return torch.zeros((), dtype=z.dtype, device=z.device)
        centred = z - z.mean(dim=0, keepdim=True)
        cov = (centred.T @ centred) / max(z.shape[0] - 1, 1)
        off_diagonal = cov - torch.diag(torch.diagonal(cov))
        return off_diagonal.pow(2).sum() / z.shape[1]

    # -- introspection -----------------------------------------------------
    def describe(self) -> dict[str, Any]:
        """Config plus parameter counts, for a model card."""
        return {
            "config": self.config.to_dict(),
            "parameters_online": int(sum(p.numel() for p in self.online.parameters())),
            "parameters_predictor": int(sum(p.numel() for p in self.predictor.parameters())),
            "target_trainable": bool(any(p.requires_grad for p in self.target.parameters())),
        }
