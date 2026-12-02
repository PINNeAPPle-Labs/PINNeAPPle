"""The governing-equation residual, evaluated where the model's state is latent.

The three models in this package have one thing in common: what they predict is not the field, it is a *code* the
field is decoded from -- an autoencoder code, a set of latent node features, a set of ROM coefficients. A physics
residual therefore has to be evaluated **after** the decoder, on the field it produces, and the gradient has to travel
back through that decoder. This module holds that one piece, so the three models do not each carry their own copy:

* :class:`GridResidual` -- a field decoded onto a structured grid, differentiated with the finite-difference or
  spectral backend of :class:`pinneapple_physics.symbolic_pde.SymbolicPDE` (``to_grid_residual_fn``). Nothing of the
  symbolic-to-torch compilation is reimplemented here: the PDE is written once as a SymPy expression and the
  derivative backend is chosen by shape, exactly as ``SymbolicPDE`` documents.
* :class:`MeshLaplacianResidual` -- a field decoded onto the nodes of a mesh graph, where a structured-grid stencil
  does not exist. The Laplacian is assembled from edge differences with :func:`pinneapple_neural.architectures.
  graphnn.utils.scatter_add`, the same message-aggregation primitive :class:`MeshGraphNet` uses. On a uniform grid
  whose edges are the four axis neighbours this is *exactly* the 5-point stencil, which is what makes the
  known-answer tests in ``tests/pinneapple_neural/test_latent_physics.py`` exact rather than approximate.

``SymbolicPDE`` is imported inside the methods that need it, not at module level: importing it pulls in SymPy and the
whole ``pinneapple_physics`` package (measured: about 7 s on the machine that wrote this), and this module is reached
by ``pinneapple_neural.architectures.register_all()`` -- so every ``import pinneapple_neural`` would pay for it.
``pinneapple_physics.symbolic_pde.gradient_backends`` defers its own heavy import for the same reason.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from ..graphnn.utils import scatter_add

if TYPE_CHECKING:  # pragma: no cover - annotation only
    from pinneapple_physics.symbolic_pde import SymbolicPDE


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

class _SelfNormalised:
    """Divide the mean square residual by a fixed divisor, so the weight a model applies is dimensionless.

    A residual has the units of whatever the equation is written in, and a plain weight on it is a number nobody can
    choose without measuring first: for ``u_t = k u_xx`` the squared residual is of order ``(k pi² u)²``, for
    ``∇²u = f`` it is of order ``f²``, and the data term it competes with is in the field's own units. Two ways to fix
    the divisor, both of them set once and then frozen:

    * ``scale=<number>`` -- the divisor the caller measured, e.g. the mean square of the source term, which turns the
      term into a *relative* residual: "what fraction of the source the field fails to explain";
    * ``normalize=True`` -- adopt the first call's value as the divisor and keep it. The term then starts at exactly 1
      and decays as the residual does, so ``weight`` reads as "the equation, at the size it started at, counts as much
      as the data".

    Either way the divisor is detached and never recomputed: a divisor that followed the residual on every call would
    keep the term at 1 forever and never let it vanish.
    """

    normalize: bool

    @property
    def scale(self) -> float | None:
        """The divisor in force, or ``None`` while the term is unnormalised."""
        return getattr(self, "_scale", None)

    @scale.setter
    def scale(self, value: float | None) -> None:
        self._scale = None if value is None else float(value)

    def reset_scale(self) -> None:
        """Forget a divisor adopted from the first call, so the next call adopts a new one."""
        self._scale: float | None = None

    def _score(self, mean_square: torch.Tensor) -> torch.Tensor:
        if getattr(self, "_scale", None) is not None:
            return mean_square / self._scale
        if not getattr(self, "normalize", False):
            return mean_square
        self._scale = float(mean_square.detach().clamp_min(torch.finfo(mean_square.dtype).tiny))
        return mean_square / self._scale


# ---------------------------------------------------------------------------
# Decoded field on a structured grid
# ---------------------------------------------------------------------------

class GridResidual(_SelfNormalised):
    """Mean square PDE residual of a field decoded onto a structured grid.

    Reuses ``SymbolicPDE.to_grid_residual_fn``: the field is already evaluated on the grid, so its derivatives come
    from the finite-difference (``"finite_difference"``) or Fourier (``"spectral"``) stencil and *not* from autograd
    through the decoder -- which is what makes this affordable on a whole trajectory at once.

    Parameters
    ----------
    pde:
        A :class:`SymbolicPDE` built with ``grad_method="finite_difference"`` or ``"spectral"`` and a
        ``grid=GridAxisSpec(...)``. An ``"autograd"`` PDE is refused: that backend differentiates a ``model(coords)``
        callable, not a field tensor, and is what :class:`LatentPINN` uses instead.
    field:
        Which decoded field of the PDE this residual is for (a ``SymbolicPDE`` may carry several).
    border:
        Cells dropped from every grid axis before averaging. The finite-difference stencil wraps around the grid
        (``pino.fd_derivative`` rolls, it does not pad), and the outermost ring of a periodic wrap is not part of the
        interior problem anyway; ``border=1`` is the safe default. ``border=0`` uses every cell.
    normalize:
        Divide by the first call's value and keep that divisor fixed -- see :class:`_SelfNormalised`.
    scale:
        An explicit divisor (e.g. the mean square of the source term), which makes the term a relative residual. Takes
        precedence over ``normalize``.

    Examples
    --------
    >>> pde = SymbolicPDE(u(t, x).diff(t) - 0.1 * u(t, x).diff(x, 2),          # doctest: +SKIP
    ...                   coord_syms=[t, x], field_syms=[u],
    ...                   grad_method="finite_difference",
    ...                   grid=GridAxisSpec(coord_names=("t", "x"), dims=(-2, -1), L=(T * dt, 1.0)))
    >>> res = GridResidual(pde, field="u", border=1)
    >>> loss = res({"u": decoded})          # (B, T, nx) -> mean square residual
    """

    def __init__(
        self,
        pde: SymbolicPDE,
        field: str = "u",
        border: int = 1,
        normalize: bool = False,
        scale: float | None = None,
    ) -> None:
        if pde.grad_method == "autograd":
            raise ValueError(
                "GridResidual needs a SymbolicPDE built with grad_method='finite_difference' or 'spectral' (a field "
                "evaluated on a grid); the 'autograd' backend differentiates a model(coords) callable -- use "
                "LatentPINN, whose residual is evaluated at scattered collocation points, for that."
            )
        if pde.grid is None:  # pragma: no cover - SymbolicPDE already refuses this combination
            raise ValueError("GridResidual needs the SymbolicPDE's grid=GridAxisSpec(...).")
        if int(border) < 0:
            raise ValueError(f"border must be >= 0, got {border}")
        self.pde = pde
        self.field = str(field)
        self.border = int(border)
        self.normalize = bool(normalize)
        self._scale: float | None = None if scale is None else float(scale)
        self._residual_fn = pde.to_grid_residual_fn()

    # -- the grid cells the residual is scored on ------------------------------------------------
    @property
    def dims(self) -> tuple[int, ...]:
        """The tensor dimensions of the field that the PDE differentiates along."""
        assert self.pde.grid is not None
        return tuple(self.pde.grid.dims)

    def _crop(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.border == 0:
            return tensor
        for dim in self.dims:
            n = tensor.shape[dim]
            if n <= 2 * self.border:
                raise ValueError(
                    f"GridResidual(border={self.border}) leaves no cell on dimension {dim} of size {n}."
                )
            keep = n - 2 * self.border
            tensor = tensor.narrow(dim, self.border, keep)
        return tensor

    # -- the residual itself ---------------------------------------------------------------------
    def field_residual(self, fields: dict[str, torch.Tensor]) -> torch.Tensor:
        """The residual at every interior cell, same shape as the decoded field (minus the border)."""
        return self._crop(self._residual_fn(fields))

    def __call__(self, fields: dict[str, torch.Tensor]) -> torch.Tensor:
        """Mean square residual over the interior cells (normalised when ``normalize=True``)."""
        return self._score(torch.mean(self.field_residual(fields) ** 2))


# ---------------------------------------------------------------------------
# Decoded field on a mesh graph
# ---------------------------------------------------------------------------

def mesh_laplacian(
    values: torch.Tensor,
    edge_index: torch.Tensor,
    pos: torch.Tensor,
) -> torch.Tensor:
    """``∇²`` of a per-node field, assembled from edge differences: ``(B, N, 1)``.

    For every directed edge ``i -> j`` the contribution ``(u_j - u_i) / |x_j - x_i|²`` is summed onto node ``i``, so a
    node's value is compared with each of its neighbours at that neighbour's own distance -- the standard
    least-squares/graph-finite-difference Laplacian.

    On a uniform grid whose edge set is the four axis neighbours this reduces *exactly* to the 5-point stencil
    ``(u_E + u_W + u_N + u_S - 4u) / h²``: the common factor ``1/h²`` cancels, which is why a residual built on it can
    be checked against a closed-form solution to round-off instead of to a modelling tolerance.

    Parameters
    ----------
    values:
        ``(B, N, 1)`` per-node field. A trailing feature axis is required so the same routine can carry several
        fields; use ``values[..., i:i + 1]`` for the i-th one.
    edge_index:
        ``(2, E)`` directed edges. Both directions of every edge must be present (mesh edges are undirected and the
        operator is symmetric); :func:`pinneapple_neural.architectures.graphnn.mgn_dynamics.triangles_to_edges`
        produces that.
    pos:
        ``(B, N, pos_dim)`` node coordinates, used for each edge's length.
    """
    if values.ndim != 3:
        raise ValueError(f"mesh_laplacian expects (B, N, 1) values, got {tuple(values.shape)}")
    src, dst = edge_index[0], edge_index[1]
    length = (pos[:, dst, :] - pos[:, src, :]).norm(dim=-1)          # (B, E)
    if torch.any(length <= 0):
        raise ValueError("mesh_laplacian: two connected nodes share coordinates (zero-length edge).")
    contribution = (values[:, dst, :] - values[:, src, :]) / length.unsqueeze(-1) ** 2
    return scatter_add(contribution, src, values.shape[1])


class MeshLaplacianResidual(_SelfNormalised):
    """Mean square Poisson residual ``∇²u - f`` of a field decoded onto mesh nodes.

    The mesh counterpart of :class:`GridResidual`, for models whose state lives on a graph (see
    :class:`.physics_mgn.PhysicsInformedMeshGraphNet`, whose node features are latent until its decoder turns them
    into a field). The residual is evaluated on the decoded field, so the gradient reaches the latent node features
    through that decoder.

    The source ``f`` is supplied per call, because on a mesh it is usually a function of the node coordinates rather
    than a constant; the residual is
    ``laplacian(u) - f``, matching the ``SymbolicPDE`` convention that the expression equals zero.

    A mesh has no regular ring of cells to drop, so which nodes the residual is scored on is decided by the caller
    through a boolean node mask -- see :meth:`__call__`.

    Parameters
    ----------
    normalize:
        Divide by the first call's value and keep that divisor fixed -- see :class:`_SelfNormalised`. With it, the
        weight a model applies to this term is dimensionless, which matters here because the squared Poisson residual
        of a field of size ``u`` is of order ``f²`` and the data loss is of order ``u²``.
    scale:
        An explicit divisor, e.g. the mean square of the source over the scored nodes: the term then reads as the
        fraction of the source the field fails to explain. Takes precedence over ``normalize``.

    Examples
    --------
    >>> res = MeshLaplacianResidual(normalize=True)
    >>> loss = res(u, g.edge_index, g.pos, source=f, mask=interior)   # doctest: +SKIP
    """

    def __init__(self, normalize: bool = False, scale: float | None = None) -> None:
        self.normalize = bool(normalize)
        self._scale: float | None = None if scale is None else float(scale)

    def field_residual(
        self,
        values: torch.Tensor,
        edge_index: torch.Tensor,
        pos: torch.Tensor,
        *,
        source: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        """``∇²u - f`` at every node, ``(B, N, 1)``."""
        lap = mesh_laplacian(values, edge_index, pos)
        if source is not None:
            lap = lap - torch.as_tensor(source, dtype=lap.dtype, device=lap.device)
        return lap

    def __call__(
        self,
        values: torch.Tensor,
        edge_index: torch.Tensor,
        pos: torch.Tensor,
        *,
        source: torch.Tensor | float | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Mean square residual over the masked nodes (every node when ``mask`` is ``None``).

        ``mask`` is ``(N,)`` or ``(B, N)`` with 1 for a node the residual is scored on -- in practice the interior
        nodes, since on a Dirichlet node the residual of the discrete problem is not zero.
        """
        res = self.field_residual(values, edge_index, pos, source=source)
        if mask is None:
            return self._score(torch.mean(res ** 2))
        weight = mask.to(res.dtype)
        if weight.ndim == 1:
            weight = weight.unsqueeze(0)
        weight = weight.unsqueeze(-1)                                  # (B, N, 1)
        return self._score((res ** 2 * weight).sum() / weight.sum().clamp_min(1.0))


# ---------------------------------------------------------------------------
# Conditions that pin a latent code to an instance
# ---------------------------------------------------------------------------

class ResidualTarget:
    """Coordinates at which a condition on the decoded field is scored, and the loss that scores it.

    A latent-space PINN trained on the residual alone is under-determined: nothing in the PDE ties a code ``z`` to
    the instance it is supposed to stand for, so the network is free to ignore ``z``. A condition closes that by
    scoring the decoded field where something about the instance is *known* -- its initial condition, its boundary
    value, a handful of measurements. Two uses of the same object:

    * anchoring, where the target is the autoencoder's own reconstruction of the input (``loss = mse(y,
      decode(z))``) -- see :func:`anchor_condition`;
    * a boundary or measurement condition, where the target is a fixed field -- see :func:`value_condition`.

    Parameters
    ----------
    name:
        Key the condition's loss is reported under in the training history.
    coords:
        ``(M, coord_dim)`` where the condition applies.
    loss:
        ``loss(y_pred, z) -> scalar``, with ``y_pred`` ``(B, M, out_dim)`` for ``B`` latent codes and ``z``
        ``(B, latent_dim)``.
    weight:
        Multiplier in the total loss.
    """

    def __init__(
        self,
        coords: torch.Tensor,
        loss: Any,
        *,
        name: str = "condition",
        weight: float = 1.0,
    ) -> None:
        self.coords = coords
        self.loss = loss
        self.name = str(name)
        self.weight = float(weight)

    def __call__(self, y_pred: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.weight * self.loss(y_pred, z)


def anchor_condition(coords: torch.Tensor, decode: Any, *, weight: float = 1.0) -> ResidualTarget:
    """The condition that ties a latent code to its instance: the decoded input, at the input's own coordinates.

    ``coords`` must be the coordinates the autoencoder's *input field* was sampled at (for a latent PINN of a
    time-dependent problem, the spatial grid at ``t = 0``), and ``decode`` maps a code ``(B, L)`` to that field
    flattened, ``(B, M)``.
    """
    def loss(y_pred: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        if y_pred.shape[-1] != 1:
            raise ValueError(
                f"anchor_condition scores a single scalar field, got {y_pred.shape[-1]} output components."
            )
        target = decode(z)
        if target.shape[-1] != y_pred.shape[1]:
            raise ValueError(
                f"anchor_condition: the decoder returns {target.shape[-1]} values but the field is predicted at "
                f"{y_pred.shape[1]} coordinates; the input field must be sampled at the same coordinates."
            )
        return torch.mean((y_pred[..., 0] - target) ** 2)

    return ResidualTarget(coords, loss, name="anchor", weight=weight)


def value_condition(
    coords: torch.Tensor,
    values: torch.Tensor,
    *,
    name: str = "boundary",
    weight: float = 1.0,
) -> ResidualTarget:
    """A condition with a known field: a Dirichlet value, an initial condition, a set of measurements.

    ``values`` is ``(M,)`` (one scalar field) or ``(M, out_dim)``, and applies to every latent code in the batch.
    """
    tensor = torch.as_tensor(values)
    target = tensor.reshape(1, -1, 1) if tensor.ndim == 1 else tensor.reshape(1, *tensor.shape)

    def loss(y_pred: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return torch.mean((y_pred - target.to(y_pred.device, y_pred.dtype)) ** 2)

    return ResidualTarget(coords, loss, name=name, weight=weight)


__all__ = [
    "GridResidual",
    "MeshLaplacianResidual",
    "mesh_laplacian",
    "ResidualTarget",
    "anchor_condition",
    "value_condition",
]
