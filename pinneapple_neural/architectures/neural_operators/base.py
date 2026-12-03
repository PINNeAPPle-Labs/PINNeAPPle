from __future__ import annotations
"""Base classes for neural operator models."""

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from ..base import BaseModel


@dataclass
class OperatorOutput:
    """
    Standard output for neural operators.

    y:
      - grid operators: (B, ..., out_channels)
      - point operators: (B, N, out_channels)
    """
    y: torch.Tensor
    losses: dict[str, torch.Tensor]
    extras: dict[str, Any]


class NeuralOperatorBase(BaseModel):
    """
    Base class for Neural Operators.

    Design:
      - Input represents a function u(x)
      - Output represents a function G(u)(x)
      - Geometry / coordinates passed explicitly
    """
    def __init__(self):
        super().__init__()

    @staticmethod
    def mse(y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.mean((y_hat - y) ** 2)
