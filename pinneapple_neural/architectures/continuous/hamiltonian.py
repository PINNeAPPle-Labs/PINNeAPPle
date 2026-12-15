"""Hamiltonian neural network for energy-conserving dynamics."""
from __future__ import annotations

import torch
import torch.nn as nn

from .base import ContinuousModelBase, ContOutput, input_gradient


class HamiltonianNeuralNetwork(ContinuousModelBase):
    """
    HNN MVP:
      - Learn Hamiltonian H(q,p)
      - Dynamics: dq/dt = dH/dp, dp/dt = -dH/dq

    The field is ``J grad H``, and the gradient is taken with :func:`input_gradient` — the chain rule written out —
    rather than with ``torch.autograd.grad`` inside ``forward``: the tracer cannot record a backward pass, so a model
    that differentiates itself here is a model that cannot be exported. The written-out form is built from the same
    weights, so it is still differentiable for training.
    """
    def __init__(self, dim_q: int, hidden: int = 128, num_layers: int = 3):
        super().__init__()
        self.dim_q = int(dim_q)
        self.dim_p = int(dim_q)

        layers = [nn.Linear(2 * self.dim_q, hidden), nn.Tanh()]
        for _ in range(max(0, int(num_layers) - 1)):
            layers += [nn.Linear(hidden, hidden), nn.Tanh()]
        layers += [nn.Linear(hidden, 1)]
        self.H = nn.Sequential(*layers)

    def forward(
        self,
        z: torch.Tensor,  # (B, 2*dim_q) = [q, p]
        *,
        y_true: torch.Tensor | None = None,  # (B, 2*dim_q)
        return_loss: bool = False,
    ) -> ContOutput:
        # Per-sample Hamiltonian, and dH/dz for each sample
        H_batch = self.H(z)  # (B, 1)
        grad = input_gradient(self.H, z)  # (B, 2*dim_q)

        qdot = grad[:, self.dim_q : self.dim_q + self.dim_p]
        pdot = -grad[:, : self.dim_q]
        dz = torch.cat([qdot, pdot], dim=-1)  # (B, 2*dim_q)

        losses: dict[str, torch.Tensor] = {
            "total": torch.zeros((), device=z.device, dtype=dz.dtype)
        }
        if return_loss and y_true is not None:
            losses["mse"] = self.mse(dz, y_true)
            losses["total"] = losses["mse"]

        return ContOutput(
            y=dz,
            losses=losses,
            extras={
                "H": H_batch,
                "H_sum": H_batch.sum(),
            },
        )
