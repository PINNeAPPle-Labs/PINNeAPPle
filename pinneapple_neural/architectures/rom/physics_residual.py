"""Closing the loop on a latent ROM: the PDE residual on the decoded trajectory.

A POD/OpInf ROM learns its latent dynamics from data alone. Its operator is whatever best reproduces the snapshots
it was given, so it inherits every imperfection of them -- noise, a short window, a mode the projection truncated --
and the error is then amplified by the rollout. What the ROM never uses is the equation the field obeys, even though
decoding a latent state is a differentiable map: the trajectory ``a_1 .. a_T`` decodes to fields on the ROM's own
grid, and the residual of the governing equation on those fields is a function of the latent dynamics' parameters.

:func:`fit_physics_informed_rom` fits the operator twice, on the same snapshots, with the same least-squares solve
for the starting point:

* ``data_only`` -- :class:`~pinneapple_neural.architectures.rom.opinf.OperatorInference` fitted to the latents
  (``.fit``), which *is* the classical POD + OpInf ROM;
* ``refined`` -- the same operator, refined by gradient descent on

  ``mse(latent trajectory, data) + weight * mean square PDE residual of the decoded trajectory``

  where the residual comes from :class:`~pinneapple_neural.architectures.latent_physics.residuals.GridResidual`, i.e.
  from the same :class:`~pinneapple_physics.symbolic_pde.SymbolicPDE` machinery the field solvers use, evaluated with
  its finite-difference backend on the decoded fields.

The data term stays in the objective because the residual alone has a trivial minimiser (the zero field satisfies
every homogeneous equation, and so does any operator that decays to it). The physics term is what the data term cannot
give: it constrains the operator where the data is thin.

Two kinds are offered, and they differ only in the feature set of the operator (:class:`OperatorInference` carries
both):

* ``kind="pod"`` -- a linear latent map ``a_{t+1} = A a_t``: the POD-Galerkin ROM whose operator is fitted from data;
* ``kind="opinf"`` -- the quadratic operator ``a_{t+1} = A a_t + H (a_t ⊗ a_t) + b`` of operator inference.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from .opinf import OperatorInference
from .pod import POD

if TYPE_CHECKING:  # pragma: no cover - annotation only
    from pinneapple_neural.architectures.latent_physics.residuals import GridResidual

_DYNAMICS = {
    # A linear, uncentred map a_{t+1} = A a_t: the POD-Galerkin operator fitted from data. Centring is off because a
    # centred linear map is affine in the uncentred state (a -> A a + (I - A) mu), which a bias-free operator cannot
    # represent -- with the default centre=True this kind is structurally unable to express even the simplest dynamics.
    "pod": dict(use_quadratic=False, use_bias=False, center=False),
    "opinf": dict(use_quadratic=True, use_bias=True),
}


@dataclass
class PhysicsInformedROM:
    """A POD ROM and the latent dynamics fitted from data beside the same dynamics refined by the residual.

    Attributes
    ----------
    pod:
        The fitted basis (fixed during the refinement -- the residual refines the *operator*, not the modes).
    residual:
        The residual term, on the decoded trajectory.
    data_only / refined:
        The two operators, fitted with the same least-squares solve and the same snapshots. ``data_only`` is the
        classical ROM, and is what an equal-budget comparison must be made against.
    field_shape:
        Shape of one decoded snapshot, i.e. the grid the trajectory lives on.
    history:
        ``{"total", "data", "residual"}`` per refinement epoch, for the record.
    """

    pod: POD
    residual: GridResidual
    data_only: OperatorInference
    refined: OperatorInference
    field_shape: tuple[int, ...]
    kind: str = "opinf"
    weight_residual: float = 1.0
    history: dict[str, list[float]] = field(default_factory=dict)

    @property
    def r(self) -> int:
        return int(self.pod.basis_.shape[1])

    # -- latent <-> field ------------------------------------------------------------------------
    def latents(self, snapshots: torch.Tensor) -> torch.Tensor:
        """Snapshots ``(B, T, D)`` -> latent trajectories ``(B, T, r)``."""
        lat = self.pod.encode(snapshots)
        return lat.reshape(snapshots.shape[0], snapshots.shape[1], -1)

    def decode_trajectory(self, a: torch.Tensor) -> torch.Tensor:
        """Latent trajectories ``(B, T, r)`` -> decoded fields ``(B, T, *field_shape)``."""
        flat = self.pod.decode(a.reshape(-1, a.shape[-1]))
        return flat.reshape(a.shape[0], a.shape[1], *self.field_shape)

    def residual_of(self, a: torch.Tensor) -> torch.Tensor:
        """Mean square PDE residual of the decoded trajectory."""
        return self.residual({self.residual.field: self.decode_trajectory(a)})

    # -- rollouts --------------------------------------------------------------------------------
    def rollout(self, a0: torch.Tensor, steps: int, *, refined: bool = True) -> torch.Tensor:
        """Latent rollout from ``a0`` ``(B, r)``: ``(B, steps+1, r)``; ``refined=False`` is the data-only ROM."""
        dynamics = self.refined if refined else self.data_only
        return dynamics.rollout(a0, steps)

    def predict(self, a0: torch.Tensor, steps: int, *, refined: bool = True) -> torch.Tensor:
        """Decoded field trajectory from a latent initial state: ``(B, steps+1, *field_shape)``."""
        return self.decode_trajectory(self.rollout(a0, steps, refined=refined))

    def predict_from_field(self, snapshot: torch.Tensor, steps: int, *, refined: bool = True) -> torch.Tensor:
        """Decoded trajectory from one full snapshot ``(D,)`` or ``(B, D)``."""
        snapshot = torch.as_tensor(snapshot)
        batched = snapshot.reshape(1, -1) if snapshot.ndim == 1 else snapshot
        return self.predict(self.pod.encode(batched), steps, refined=refined)


def fit_physics_informed_rom(
    snapshots: torch.Tensor,
    *,
    pod: POD,
    residual: GridResidual,
    field_shape: tuple[int, ...],
    kind: str = "opinf",
    weight_residual: float = 1.0,
    epochs: int = 200,
    lr: float = 1e-3,
    log_every: int = 0,
) -> PhysicsInformedROM:
    """Fit a data-only latent ROM and the same ROM refined against the PDE residual of its decoded trajectory.

    Parameters
    ----------
    snapshots:
        ``(B, T, D)`` -- one or more trajectories, aligned in time, flattened over the field. The POD basis must
        already be fitted; it is not moved by the refinement.
    residual:
        A :class:`~pinneapple_neural.architectures.latent_physics.residuals.GridResidual` whose
        ``grid=GridAxisSpec(...)`` describes the layout ``(batch, time, *field_shape)`` of the decoded trajectory (for
        a 1-D field in space: ``coord_names=("x", "t"), dims=(-1, -2)``).
    field_shape:
        The shape of one decoded snapshot on the grid, e.g. ``(nx,)``.
    kind:
        ``"pod"`` (linear latent map) or ``"opinf"`` (quadratic operator).
    weight_residual:
        Multiplier on the mean square residual. The data term keeps weight 1, in units of the latent state's own
        variance; see the module docstring for why it stays in the objective at all.

    Returns
    -------
    PhysicsInformedROM holding both operators.
    """
    key = str(kind).lower()
    if key not in _DYNAMICS:
        raise KeyError(f"kind must be one of {sorted(_DYNAMICS)}, got {kind!r}")

    snapshots = torch.as_tensor(snapshots)
    if snapshots.ndim != 3:
        raise ValueError(f"fit_physics_informed_rom expects (B, T, D) snapshots, got {tuple(snapshots.shape)}.")
    latents = pod.encode(snapshots).reshape(snapshots.shape[0], snapshots.shape[1], -1)

    data_only = OperatorInference(r=latents.shape[-1], **_DYNAMICS[key]).fit(latents)
    refined = copy.deepcopy(data_only)

    weights = refined.W.detach().clone().requires_grad_(True)
    refined.W = weights
    opt = torch.optim.Adam([weights], lr=float(lr))

    rom = PhysicsInformedROM(
        pod=pod, residual=residual, data_only=data_only, refined=refined, field_shape=tuple(field_shape),
        kind=key, weight_residual=float(weight_residual), history={"total": [], "data": [], "residual": []},
    )

    steps = latents.shape[1] - 1
    t0 = time.time()
    for epoch in range(int(epochs)):
        a = refined.rollout_differentiable(latents[:, 0, :], steps)      # (B, T, r)
        loss_data = torch.mean((a - latents) ** 2)
        loss_residual = rom.residual_of(a)
        total = loss_data + float(weight_residual) * loss_residual

        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step()

        rom.history["total"].append(float(total.detach()))
        rom.history["data"].append(float(loss_data.detach()))
        rom.history["residual"].append(float(loss_residual.detach()))
        if log_every and (epoch + 1) % int(log_every) == 0:
            print(
                f"  rom epoch {epoch + 1:5d}/{epochs}  total {rom.history['total'][-1]:.4e}  "
                f"data {rom.history['data'][-1]:.4e}  residual {rom.history['residual'][-1]:.4e}  "
                f"{time.time() - t0:5.0f}s",
                flush=True,
            )

    refined.W = weights.detach().clone()
    return rom


__all__ = ["PhysicsInformedROM", "fit_physics_informed_rom"]
