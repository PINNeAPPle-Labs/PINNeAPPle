"""Operator-family rows of a field benchmark: the architectures that are not "attention over a point set".

``models.py`` brings the point operators and ``external.py`` the PhysicsNeMo ones. This module adds the three families
a field-surrogate study is normally asked about and that were missing from the table — the spectral operator (FNO), the
Galerkin/kernel operator (GNO) and the branch/trunk operator (DeepONet) — plus the row of this repository's geometry
token operator, which is the one the study is about.

Each adapter carries in its ``notes`` the compromise it had to make to answer a benchmark whose samples are *point
clouds* rather than grids, because that compromise is part of what the row's number means:

* **FNO** is a spectral operator over a regular axis. On a point cloud there is no axis, so the cloud is linearised
  by a **Morton (Z-order) curve** — the space-filling order that keeps neighbours close, which is the standard way to
  give a 1-D spectral model a locality that a random ordering would destroy. The row's error therefore includes the
  ordering, and it is not the error the same FNO would have on a Cartesian grid.
* **GNO** (``GalerkinNeuralOperator``) builds a learned global basis from the coordinates and projects onto it. That
  is a Galerkin operator, **not** the graph-kernel operator of Li et al. 2020; the library's own docstring says so and
  the row does not relabel it. The graph family is represented on this table by ``edgeconv`` (a k-NN graph rebuilt
  every layer) and by ``pointnet``.
* **DeepONet**'s branch reads a fixed-width sensor vector. A cloud has no fixed sensors, so the branch reads a
  **descriptor** of the cloud — the masked mean, spread, minimum and maximum of its coordinates, plus the design vector
  — and the trunk reads the query coordinates. The row is DeepONet with a descriptor branch; the note says so.

Nothing here is a stand-in wearing another architecture's name. The row named ``fno`` is the library's
``FourierNeuralOperator``, the row named ``deeponet`` is the library's ``DeepONet``, and the row named ``gno`` is the
library's ``GalerkinNeuralOperator``; only the *bridge* to the point-set contract is written here.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from pinneapple_neural.architectures.neural_operators.deeponet import DeepONet
from pinneapple_neural.architectures.neural_operators.fno import FourierNeuralOperator
from pinneapple_neural.architectures.neural_operators.geotokens import GeometryTokenOperator
from pinneapple_neural.architectures.neural_operators.gno import GalerkinNeuralOperator

__all__ = ["design_of", "morton_order", "GeometryTokenRow", "FourierRow", "GalerkinRow", "DeepONetRow"]


def design_of(extra: torch.Tensor | None, mask: torch.Tensor | None) -> torch.Tensor | None:
    """The per-sample design vector: the masked mean of the channel the benchmark broadcast to every node.

    ``extra`` is (B, N, E) and constant along N by the dataset contract, so the mean is the value; taking the mean
    rather than the first node is what keeps a padded batch honest — a sample whose first node happens to be padding
    would otherwise contribute a zero design instead of its own.
    """
    if extra is None:
        return None
    if extra.dim() == 2:
        return extra
    if mask is None:
        return extra.mean(dim=1)
    weight = mask.unsqueeze(-1).to(extra.dtype)
    return (extra * weight).sum(dim=1) / weight.sum(dim=1).clamp(min=1.0)


def morton_order(coords: torch.Tensor, mask: torch.Tensor | None = None, bits: int = 10) -> torch.Tensor:
    """``(B, N)`` indices that order every sample's points along a 3-D Morton (Z-order) curve, padding last.

    Quantising to ``bits`` per axis and interleaving the bits gives every point a key whose numeric order follows the
    curve; points that fall in the same cell keep their original relative order (``torch.argsort`` is stable). Invalid
    points are pushed to the end so that the sequence an FNO sees is a contiguous run of real geometry followed by a
    block of padding, instead of padding scattered through the domain.
    """
    b, n, _ = coords.shape
    pts = coords.detach()
    lo = pts.amin(dim=1, keepdim=True)
    span = (pts.amax(dim=1, keepdim=True) - lo).clamp_min(1e-9)
    q = torch.clamp(((pts - lo) / span * ((1 << bits) - 1)).round().to(torch.long), 0, (1 << bits) - 1)
    key = torch.zeros(b, n, dtype=torch.long, device=coords.device)
    for bit in range(bits):
        for axis in range(3):
            key |= ((q[..., axis] >> bit) & 1) << (3 * bit + axis)
    if mask is not None:
        key = key + torch.where(mask, torch.zeros_like(key), torch.full_like(key, 1 << 62))
    return torch.argsort(key, dim=1, stable=True)


class _RowBase(nn.Module):
    """Shared plumbing: the per-node channels the benchmark hands over, and the frame loop of a transient field."""

    def __init__(self, *, out_dim: int, extra_dim: int, transient: bool = False, n_frames: int = 8):
        super().__init__()
        self.out_dim = int(out_dim)
        self.extra_dim = int(extra_dim)
        self.transient = bool(transient)
        self.n_frames = int(n_frames)

    @staticmethod
    def _node_features(x: torch.Tensor, thickness: torch.Tensor | None,
                       extra: torch.Tensor | None) -> torch.Tensor:
        parts = [x]
        if extra is not None:
            parts.append(extra)
        if thickness is None:
            parts.append(torch.ones(x.shape[:2], dtype=x.dtype, device=x.device).unsqueeze(-1))
        else:
            parts.append(thickness.unsqueeze(-1) if thickness.dim() == x.dim() - 1 else thickness)
        return torch.cat(parts, dim=-1)


class GeometryTokenRow(_RowBase):
    """The geometry token operator on the benchmark's batch contract.

    The design channels are its condition ``xi``, the per-node scalar (a wall thickness, an arc length) enters as a
    node feature, and the frame loop of a transient field encodes the geometry **once** and decodes every frame — the
    latent depends only on the cloud and the condition, so recomputing it per frame would be the exact waste the
    architecture exists to avoid.

    Every keyword that is not the row's own is forwarded to the operator, so the ablation rows are the *same* bridge
    with one design choice moved — which is the only way an ablation measures the choice and not the plumbing.
    """

    def __init__(self, *, out_dim: int, extra_dim: int, dim: int = 96, blocks: int = 4, heads: int = 4,
                 latent_tokens: int = 128, sample_points: int = 512, transient: bool = False, n_frames: int = 8,
                 **operator_kwargs):
        super().__init__(out_dim=out_dim, extra_dim=extra_dim, transient=transient, n_frames=n_frames)
        self.model = GeometryTokenOperator(in_dim=3, out_dim=out_dim, dim=dim, blocks=blocks, heads=heads,
                                           latent_tokens=latent_tokens, sample_points=sample_points,
                                           n_params=extra_dim, node_features=1, **operator_kwargs)

    def forward(self, x, *, part=None, part_id=None, thickness=None, extra=None, time=None, mask=None, **_):
        params = design_of(extra, mask)
        feats = (torch.ones(x.shape[:2], dtype=x.dtype, device=x.device).unsqueeze(-1)
                 if thickness is None else thickness.unsqueeze(-1))
        published = self.model.encode(x, params=params, mask=mask, features=feats)
        if time is None:
            return self.model.decode(x, published, params=params, features=feats, query_mask=mask)
        frames = [self.model.decode(x, published, params=params, features=feats, query_mask=mask)
                  for _ in range(time.shape[1])]
        return torch.stack(frames, dim=1)


class FourierRow(_RowBase):
    """FNO-1D over the cloud linearised by a Morton curve (see the module docstring for what that costs)."""

    def __init__(self, *, out_dim: int, extra_dim: int, width: int = 96, modes: int = 24, layers: int = 4,
                 **kwargs):
        super().__init__(out_dim=out_dim, extra_dim=extra_dim, **kwargs)
        self.in_channels = 3 + extra_dim + 1
        self.fno = FourierNeuralOperator(in_channels=self.in_channels, out_channels=out_dim, width=width,
                                         modes=modes, layers=layers)

    def _ordered_forward(self, feat: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        order = morton_order(feat[..., :3], mask)
        inverse = torch.argsort(order, dim=1)
        seq = torch.gather(feat, 1, order.unsqueeze(-1).expand(-1, -1, feat.shape[-1]))
        out = self.fno(seq.transpose(1, 2)).y.transpose(1, 2)
        return torch.gather(out, 1, inverse.unsqueeze(-1).expand(-1, -1, out.shape[-1]))

    def forward(self, x, *, part=None, part_id=None, thickness=None, extra=None, time=None, mask=None, **_):
        feat = self._node_features(x, thickness, extra)
        if time is None:
            return self._ordered_forward(feat, mask)
        frames = [self._ordered_forward(feat, mask) for _ in range(time.shape[1])]
        return torch.stack(frames, dim=1)


class GalerkinRow(_RowBase):
    """Galerkin operator: a learned global basis over the coordinates, coefficients, reconstruction."""

    def __init__(self, *, out_dim: int, extra_dim: int, basis_dim: int = 64, **kwargs):
        super().__init__(out_dim=out_dim, extra_dim=extra_dim, **kwargs)
        self.in_channels = 3 + extra_dim + 1
        self.gno = GalerkinNeuralOperator(in_dim=self.in_channels, out_dim=out_dim, basis_dim=basis_dim)
        # the basis net is a LazyLinear: materialise it here, before the trainer builds its optimizer, so that no
        # parameter is created after the optimizer already captured the list. The basis is an orthonormalised QR of
        # the projected coordinates, so it has rank min(N, basis_dim) — the dummy forward needs at least basis_dim
        # nodes or the coefficient operator is built for a width the basis can never reach.
        with torch.no_grad():
            n = max(int(basis_dim), 16)
            self.gno(torch.zeros(1, n, self.in_channels), coords=torch.zeros(1, n, 3))

    def forward(self, x, *, part=None, part_id=None, thickness=None, extra=None, time=None, mask=None, **_):
        feat = self._node_features(x, thickness, extra)
        if time is None:
            return self.gno(feat, coords=x).y
        frames = [self.gno(feat, coords=x).y for _ in range(time.shape[1])]
        return torch.stack(frames, dim=1)


class DeepONetRow(_RowBase):
    """DeepONet with a descriptor branch: the cloud summarised to a fixed vector, the trunk on the query point."""

    def __init__(self, *, out_dim: int, extra_dim: int, modes: int = 64, hidden: int = 128, depth: int = 2,
                 **kwargs):
        super().__init__(out_dim=out_dim, extra_dim=extra_dim, **kwargs)
        self.branch_dim = 12 + extra_dim                      # mean/spread/min/max of x, y, z, then the design
        self.deeps = DeepONet(branch_dim=self.branch_dim, trunk_dim=3, out_dim=out_dim, hidden=hidden,
                              modes=modes, depth=depth, trunk_activation=True)

    @staticmethod
    def _descriptor(x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if mask is None:
            weight = torch.ones(x.shape[:2], dtype=x.dtype, device=x.device)
        else:
            weight = mask.to(x.dtype)
        count = weight.sum(dim=1, keepdim=True).clamp(min=1.0)
        mean = (x * weight.unsqueeze(-1)).sum(dim=1) / count
        var = (((x - mean.unsqueeze(1)) ** 2) * weight.unsqueeze(-1)).sum(dim=1) / count
        big = torch.where(weight.unsqueeze(-1) > 0, x, torch.full_like(x, float("inf")))
        small = torch.where(weight.unsqueeze(-1) > 0, x, torch.full_like(x, float("-inf")))
        low, high = big.amin(dim=1), small.amax(dim=1)
        low = torch.where(torch.isfinite(low), low, torch.zeros_like(low))
        high = torch.where(torch.isfinite(high), high, torch.zeros_like(high))
        return torch.cat([mean, torch.sqrt(var.clamp_min(0.0)), low, high], dim=-1)

    def _branch_of(self, x, extra, mask) -> torch.Tensor:
        descriptor = self._descriptor(x, mask)
        design = design_of(extra, mask)
        return descriptor if design is None else torch.cat([descriptor, design], dim=-1)

    def forward(self, x, *, part=None, part_id=None, thickness=None, extra=None, time=None, mask=None, **_):
        branch = self._branch_of(x, extra, mask)
        if time is None:
            return self.deeps(branch, x).y
        frames = [self.deeps(branch, x).y for _ in range(time.shape[1])]
        return torch.stack(frames, dim=1)
