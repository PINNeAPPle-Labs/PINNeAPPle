"""Symplectic ODE network for structure-preserving dynamics."""
from __future__ import annotations

import torch
import torch.nn as nn

from .base import ContinuousModelBase, ContOutput, input_gradient


class SymplecticODENet(ContinuousModelBase):
    """
    Symplectic ODE-Net:

      - Learns separable Hamiltonian: H(q,p)=T(p)+V(q)
      - Field is Hamiltonian by construction
      - Provides symplectic integrator (Stormer–Verlet) for rollout

    Both derivatives are taken with :func:`input_gradient` — the chain rule written out — rather than with
    ``torch.autograd.grad``: a backward pass inside ``forward`` is what the tracer cannot record, and a model that
    differentiates itself there is a model that cannot be exported. The written-out form uses the same weights, so
    training and higher derivatives still work.
    """

    def __init__(self, dim_q: int, hidden: int = 128):
        super().__init__()
        self.dim_q = int(dim_q)

        self.T = nn.Sequential(
            nn.Linear(dim_q, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

        self.V = nn.Sequential(
            nn.Linear(dim_q, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    # --------------------------------------------------
    # Hamiltonian and vector field
    # --------------------------------------------------

    def hamiltonian(self, q: torch.Tensor, p: torch.Tensor):
        return self.T(p) + self.V(q)  # (N,1)

    def vector_field(self, z: torch.Tensor):
        assert z.shape[1] == 2 * self.dim_q, "Input must have dimension 2*dim_q"

        q = z[:, :self.dim_q]
        p = z[:, self.dim_q:]

        H = self.hamiltonian(q, p)  # (N,1)

        # dz/dt = J grad H, with the gradient of the separable Hamiltonian taken term by term
        qdot = input_gradient(self.T, p)
        pdot = -input_gradient(self.V, q)

        dz = torch.cat([qdot, pdot], dim=-1)
        return dz, H

    # --------------------------------------------------
    # Forward (field evaluation)
    # --------------------------------------------------

    def forward(self, z: torch.Tensor, *, y_true=None, return_loss=False) -> ContOutput:
        dz, H = self.vector_field(z)

        losses = {"total": torch.tensor(0.0, device=z.device)}

        if return_loss and y_true is not None:
            mse = self.mse(dz, y_true)
            losses["mse"] = mse
            losses["total"] = mse

        return ContOutput(y=dz, losses=losses, extras={"H": H})

    # --------------------------------------------------
    # Symplectic Integrator (Stormer–Verlet)
    # --------------------------------------------------

    @torch.no_grad()
    def symplectic_step(self, z: torch.Tensor, dt: float):
        """
        One Stormer–Verlet step.
        z: (N, 2*dim_q)
        dt: timestep
        """
        q = z[:, :self.dim_q]
        p = z[:, self.dim_q:]

        # the same two derivatives the field uses, evaluated at the half-step positions
        p_half = p - 0.5 * dt * input_gradient(self.V, q)
        q_new = q + dt * input_gradient(self.T, p_half)
        p_new = p_half - 0.5 * dt * input_gradient(self.V, q_new)

        return torch.cat([q_new, p_new], dim=-1)

    @torch.no_grad()
    def rollout(self, z0: torch.Tensor, dt: float, steps: int):
        """
        Perform multiple symplectic steps.
        Returns trajectory tensor of shape (steps+1, N, 2*dim_q)
        """
        traj = [z0]
        z = z0

        for _ in range(steps):
            z = self.symplectic_step(z, dt)
            traj.append(z)

        return torch.stack(traj)
