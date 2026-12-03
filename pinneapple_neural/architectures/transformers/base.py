from __future__ import annotations
"""Base classes for time series transformer models."""

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from ..base import BaseModel


@dataclass
class TSOutput:
    """
    Standard output for time-series transformers in Pinneapple.
    """
    y: torch.Tensor               # (B, H, out_dim) or (B, T, out_dim) depending on mode
    losses: dict[str, torch.Tensor]
    extras: dict[str, Any]


class TimeSeriesModelBase(BaseModel):
    """
    Base class for sequence forecasting models.

    Conventions (MVP):
      - x_past:  (B, L, in_dim)
      - x_future:(B, H, future_dim) optional known future features (calendar, forcing, etc.)
      - returns y: (B, H, out_dim)

    The models themselves are architecture-only; training module will handle splits/metrics later.
    """
    def __init__(self):
        super().__init__()

    def forward(
        self,
        x_past: torch.Tensor,
        *,
        x_future: torch.Tensor | None = None,
        y_future: torch.Tensor | None = None,  # optional teacher forcing / loss computation
        return_loss: bool = False,
    ) -> TSOutput:
        raise NotImplementedError

    @staticmethod
    def mse(y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.mean((y_hat - y) ** 2)
