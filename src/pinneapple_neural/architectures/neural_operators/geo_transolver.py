"""GeoTransolver — the geometry-aware Transolver, clean-room from the published method.

Method
------
Wu et al., "Transolver: A Fast Transformer Solver for PDEs on General Geometries", ICML 2024
(arXiv:2402.02366) slices the attention by learned *physics tokens*: every point is softly assigned to ``M`` states,
the states are the weighted mean of their points, attention runs among the ``M`` states, and the answer is broadcast
back with the same weights. The assignment is learnt from the point features alone — the mesh, the neighbourhood and
the shape play no part in it.

GeoTransolver is the variant the GPU vendor names beside MeshGraphNet for crash and transient structural dynamics: the
slicing gains a *second reading*, geometric rather than learned. A point's neighbourhood is named by a ball query
over the mesh (a radius and a scale are inputs, not learnt), the contents of that ball are encoded by a cheap
permutation-invariant geometry encoder, and the attention mixes the physics-token reading with the geometric
membership one. Nothing here is ported from a vendor file and no vendor weights are used: the architecture is
rebuilt from its description, which is what the issue asks for, and the claim this module supports is narrow — that
this reimplementation behaves like the published architecture *on our data*, within the metrics the benchmark
reports. It is not a parity claim against an implementation we cannot run.

What is geometric (and what is not)
-----------------------------------
* ``slicing``: the assignment logits are ``to_slice(x) + to_geo(g)`` where ``g`` is the geometry descriptor of the
  point's ball. The ball is ``|p_j - p_i| <= radius * scale``; ``radius`` arrives per node (a shell is thin, a
  bracket is not) and ``scale`` is the multi-scale multiplier.
* ``membership``: a second path attends over the neighbours the ball named — the geometric membership reading —
  and is added to the physics-token result through a learned per-channel gate.
* ``multi-scale``: two or three radii, mixed by a learned softmax over the scales. The mix is recorded as a
  diagnostic (``GeoTransolver.last_diagnostics["scale_mix"]``), because a scale that collapses to one radius is a
  multi-scale model that is not using its scales.
* ``cost``: the two paths are timed separately when ``measure_cost=True`` — the point of the comparison is that the
  geometry is not free, and a single number for the whole forward hides which half got expensive.

Memory
------
Neither reading ever materialises an ``N x N`` tensor. The ball query runs over node chunks (``chunk_size``) and
keeps at most ``max_neighbours`` per node, and the geometry encoder and the local attention walk the same chunks, so
the peak is ``O(chunk_size * max_neighbours * dim)`` — a mesh ten times larger makes the loop longer, not the
tensors. ``chunk_size=None`` runs one chunk (the dense form of the same code); the two agree bit for bit, which is
what ``tests/pinneapple_neural/test_geo_transolver.py`` asserts.

Input contract
--------------
``forward(x, *, positions=None, radius=None, mask=None)`` with ``x`` of shape ``(B, N, in_dim)``:

* the first ``pos_dim`` (default 3) channels are **coordinates** — they are what the ball query runs on, and the
  same coordinates have to be in ``x`` for the operator to see geometry at all. Pass ``positions=`` to override.
* the remaining channels are **node features**: per-node scalars such as a wall thickness, a part one-hot or a
  design vector broadcast to every node.
* **mesh connectivity is not required**: the neighbourhood is a radius graph over the coordinates, which is why the
  operator works on a point cloud, an unstructured mesh and a resampled surface alike. When the mesh is known,
  ``radius`` is the mesh's edge length and the ball is the element stencil.
* ``mask`` ``(B, N)`` marks the real nodes of a padded batch: a padded node is nobody's neighbour and sees an empty
  ball, so a component encoded on its own does not change the answer of the component beside it.
* optional ``part_ids`` ``(B, N)``: as many extra one-hot channels as there are parts, prepended to the features by
  the caller. The operator itself reads them as features — a learned slice is allowed to split on `part`, a ball is
  not, and conflating the two would make the ablation unreadable.

Example
-------
    from pinneapple_neural.architectures.neural_operators import GeoTransolver
    op = GeoTransolver(in_dim=4, out_dim=3, dim=32, depth=2, radius=0.08, scales=(1.0, 2.0))
    op(torch.randn(1, 500, 4)).y.shape          # (1, 500, 3)
    op.last_diagnostics["scale_mix"]            # the recorded multi-scale mix
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import torch
import torch.nn as nn

from .base import NeuralOperatorBase, OperatorOutput

__all__ = ["BallNeighbourhood", "ball_query", "suggest_radius", "BallGeometryEncoder", "GeometricSliceAttention",
           "GeoTransolverBlock", "GeoTransolver"]


# ------------------------------------------------------------------------------------------------------------------
# the ball query: the whole reason the module exists, and the only part allowed to touch N x N
# ------------------------------------------------------------------------------------------------------------------

def _as_radius(radius, *, like: torch.Tensor) -> torch.Tensor:
    """Broadcast a scalar, a ``(N,)`` or a ``(B, N)`` radius to ``(B, N)`` on the dtype/device of ``like``."""
    r = torch.as_tensor(radius, dtype=like.dtype, device=like.device)
    if r.ndim == 0:
        return r.expand(like.shape[0], like.shape[1])
    if r.ndim == 1:
        return r.unsqueeze(0).expand(like.shape[0], -1)
    return r


@dataclass
class BallNeighbourhood:
    """The result of one ball query: for every center, at most ``K`` neighbours inside the radius.

    ``index`` holds ``points`` indices; ``keep`` says whether that slot is a real neighbour (a node near a boundary
    keeps fewer than ``K``), and ``distance`` is the euclidean distance in coordinate units. ``radius`` is the
    per-center radius that was used, so a caller can tell a ball that was empty because the mesh is coarse from one
    that was empty because the radius was wrong.
    """
    index: torch.Tensor        # (B, N, K) long
    keep: torch.Tensor         # (B, N, K) bool
    distance: torch.Tensor     # (B, N, K)
    radius: torch.Tensor       # (B, N)
    scale: float = 1.0

    @property
    def counts(self) -> torch.Tensor:
        """Neighbours per center, ``(B, N)`` — a padded or isolated node reads 0."""
        return self.keep.sum(-1)

    def gather(self, features: torch.Tensor) -> torch.Tensor:
        """``features`` ``(B, M, D)`` gathered at the ball, ``(B, N, K, D)``, zero outside the ball.

        One flat ``index_select`` over ``(B*M, D)`` rather than a last-dimension gather with an expanded index: the
        two compute the same tensor, and the backward of the flat form is a contiguous scatter-add, which on CPU is
        several times cheaper than the expanded one (this is the hottest line of the operator, and the reason the
        geometry has a price at all).
        """
        B, M, D = features.shape
        N, K = self.index.shape[1], self.index.shape[2]
        offset = torch.arange(B, device=self.index.device).view(B, 1, 1) * M
        flat = (self.index + offset).reshape(-1)                              # (B*N*K,)
        out = features.reshape(B * M, D).index_select(0, flat).reshape(B, N, K, D)
        return out * self.keep.unsqueeze(-1).to(out.dtype)


def ball_query(centers: torch.Tensor, points: torch.Tensor, radius, *, max_neighbours: int = 16,
               chunk_size: int | None = 512, valid: torch.Tensor | None = None) -> BallNeighbourhood:
    """The ``max_neighbours`` nearest points to every center within ``radius`` — chunked, never ``N x N``.

    Parameters
    ----------
    centers : (B, N, 3)
        One row per query.
    points : (B, M, 3)
        The candidates. The ordinary case is ``points is centers``; an overlapping window (a stencil on a rotated
        patch) is allowed and simply sorts among ``M`` candidates.
    radius : float | (N,) | (B, N)
        The search radius, in the units of the coordinates. Per-node radii are the reason it is an input: a shell
        element and a solid block do not want the same neighbourhood size.
    max_neighbours : int
        ``K``. A ball with more than ``K`` points keeps its ``K`` nearest; a ball with fewer keeps fewer and says so
        through ``keep``.
    chunk_size : int | None
        Centers per block. ``None`` (or a value at least as large as the number of centers) runs one block: that is
        the dense form of exactly this code, and it is the reference the chunked path is tested against.
    valid : (B, M) bool, optional
        Which candidates exist. A padded node of a batched mesh is not a candidate, and a padded center sees an
        empty ball rather than the origin's neighbours.

    Notes
    -----
    A valid center is always its own neighbour: the distance to itself is 0, which no positive radius excludes. So
    ``counts >= 1`` on every valid center, a coarse mesh cannot produce an empty mean, and the geometry encoder
    always has something to read. A radius of exactly 0 would break that, and is refused.

    Returns
    -------
    BallNeighbourhood
        ``index``/``keep``/``distance`` of shape ``(B, N, K)``, ``radius`` ``(B, N)``.
    """
    if centers.ndim != 3 or centers.shape[-1] != 3:
        raise ValueError(f"centers must be (B, N, 3), got {tuple(centers.shape)}")
    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError(f"points must be (B, M, 3), got {tuple(points.shape)}")
    if centers.shape[0] != points.shape[0]:
        raise ValueError(f"centers and points disagree on the batch: {centers.shape[0]} vs {points.shape[0]}")
    if int(max_neighbours) < 1:
        raise ValueError("max_neighbours must be at least 1")
    B, N, _ = centers.shape
    M = points.shape[1]
    K = min(int(max_neighbours), M)
    r = _as_radius(radius, like=centers)
    if bool((r <= 0).any()):
        raise ValueError("radius must be positive: a ball of radius 0 keeps nothing, not even the center")

    step = N if chunk_size is None else max(1, int(chunk_size))
    idx = torch.zeros(B, N, K, dtype=torch.long, device=centers.device)
    keep = torch.zeros(B, N, K, dtype=torch.bool, device=centers.device)
    dist = torch.zeros(B, N, K, dtype=centers.dtype, device=centers.device)

    for start in range(0, N, step):
        stop = min(start + step, N)
        c = centers[:, start:stop]                                        # (B, c, 3)
        # the exact distance, not ``torch.cdist``: the matrix-multiplication form of cdist evaluates
        # sqrt(|x|^2 + |y|^2 - 2 x.y), which loses most of its digits for two points that are close -- a node's
        # distance to *itself* comes out around 1e-4 instead of 0, and a radius smaller than that would push the
        # node out of its own ball. The direct form costs a factor of three in flops, is exact where it matters,
        # and is the reason a test can assert that every kept neighbour really is inside the radius.
        d = (c.unsqueeze(2) - points.unsqueeze(1)).norm(dim=-1)            # (B, c, M) -- the only large tensor
        d = d.masked_fill(d > r[:, start:stop, None], float("inf"))        # the radius, respected exactly
        if valid is not None:
            d = d.masked_fill(~valid[:, None, :], float("inf"))            # padding is not a neighbour
            d = d.masked_fill(~valid[:, start:stop, None], float("inf"))   # nor is a padded center its own
        d, order = torch.topk(d, k=K, dim=-1, largest=False)
        idx[:, start:stop] = order
        keep[:, start:stop] = torch.isfinite(d)
        dist[:, start:stop] = torch.where(torch.isfinite(d), d, torch.zeros_like(d))
    return BallNeighbourhood(idx, keep, dist, r)


def _masked_moments(ball: BallNeighbourhood, pos: torch.Tensor) -> torch.Tensor:
    """Eight permutation-invariant scalars per center describing the ball's geometry, ``(B, N, 8)``.

    They are moments of the relative positions, not a learned message: mean radial distance and its spread, the
    centroid offset (where the ball sits relative to the node — what a free surface, an edge or a contact patch
    looks like), the mean squared radius, the closest neighbour distance and the occupancy. All of them are
    reductions over a set, so a different node ordering of the same ball gives the same numbers. The relative
    positions are gathered at the ball, ``(B, N, K, 3)`` — never ``(B, N, M, 3)``, which is the tensor that would
    make the memory bound a lie.
    """
    rolled = ball.gather(pos)                                               # (B, N, K, 3), zero outside the ball
    rel = rolled - pos.unsqueeze(2)
    w = ball.keep.unsqueeze(-1).to(rel.dtype)
    n = ball.counts.to(rel.dtype)
    denom = n.clamp(min=1.0)
    radial = ball.distance
    r = ball.radius.clamp(min=1e-9)
    mean_r = (radial * ball.keep).sum(-1) / denom
    var_r = (((radial - mean_r.unsqueeze(-1)) ** 2) * ball.keep).sum(-1) / denom
    centroid = (rel * w).sum(2) / denom.unsqueeze(-1)                       # (B, N, 3)
    mean_r2 = ((radial ** 2) * ball.keep).sum(-1) / denom
    nearest = torch.where(ball.keep, radial, torch.full_like(radial, float("inf"))).min(-1).values
    nearest = torch.nan_to_num(nearest, posinf=0.0)
    occ = n / float(max(ball.index.shape[-1], 1))
    stats = torch.stack([mean_r / r, torch.sqrt(var_r.clamp(min=0.0)) / r,
                         centroid[..., 0] / r, centroid[..., 1] / r, centroid[..., 2] / r,
                         mean_r2 / (r * r), nearest / r, occ], dim=-1)
    # an empty ball (a padded node) has no moments: report zeros instead of dividing a real number by zero
    return torch.where((n > 0).unsqueeze(-1), stats, torch.zeros_like(stats))


def suggest_radius(pos: torch.Tensor, mask: torch.Tensor | None = None, *, neighbours: int = 6,
                   sample: int = 256, chunk_size: int = 128) -> float:
    """A radius that keeps about ``neighbours`` points in a typical ball: the mean distance to the k-th nearest.

    A radius is an input to the operator and has to come from somewhere; guessing it is how a ball ends up holding
    one point (the node itself) or the whole mesh. The measurement is over at most ``sample`` centers and at most
    ``chunk_size`` at a time, so it costs a fraction of one ball query. It is a *starting point*: the ablation in
    ``benchmarks/geo_transolver`` sweeps the radius around it, because the useful radius is a property of the mesh
    and of the field, not of the architecture.
    """
    if pos.ndim != 3:
        raise ValueError(f"pos must be (B, N, 3), got {tuple(pos.shape)}")
    B, N, _ = pos.shape
    if N <= int(neighbours):
        raise ValueError(f"{N} points cannot give a {neighbours}-neighbour distance")
    gen = torch.Generator().manual_seed(0)
    hits: list[torch.Tensor] = []
    for b in range(B):
        pool = torch.arange(N) if mask is None else torch.nonzero(mask[b].cpu()).view(-1)
        take = min(int(sample), int(pool.numel()))
        picks = pool[torch.randperm(int(pool.numel()), generator=gen)[:take]].to(pos.device)
        points = pos[b] if mask is None else pos[b][mask[b]]
        for start in range(0, int(take), int(chunk_size)):
            d = torch.cdist(pos[b][picks[start:start + int(chunk_size)]], points)
            hits.append(torch.topk(d, k=min(int(neighbours) + 1, d.shape[-1]), dim=-1, largest=False).values[:, -1])
    dist = torch.cat(hits)
    if not bool(torch.isfinite(dist).all()):
        raise ValueError("suggest_radius found non-finite distances: the coordinates carry NaN or infinity")
    return float(dist.mean())


class BallGeometryEncoder(nn.Module):
    """A cheap, permutation-invariant read of the ball contents: moments of the relative positions plus the mean of
    a linear projection of the neighbours' features, through a two-layer MLP.

    This is deliberately not a GNN stack: one linear projection of the neighbour features, one masked mean, eight
    scalar moments, two layers. The published description asks for a geometry encoder that is *cheap* — the
    attention among the physics tokens is what does the work — and a deeper stack would make the ablation report the
    encoder instead of the geometry.

    Multi-scale: one ball per scale, one MLP per scale, mixed by a learned softmax over the scales. The mix is
    returned so that a run in which it collapsed to a single scale can be seen for what it is.
    """

    N_STATS = 8

    def __init__(self, dim: int, scales: tuple[float, ...] = (1.0,), multi_scale: bool = True,
                 hidden: int | None = None):
        super().__init__()
        self.scales = tuple(float(s) for s in scales) if multi_scale and len(tuple(scales)) > 1 else (1.0,)
        self.multi_scale = bool(multi_scale) and len(self.scales) > 1
        hidden = int(hidden or max(dim, 2 * self.N_STATS))
        self.proj = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in self.scales])
        self.mlp = nn.ModuleList([nn.Sequential(nn.Linear(dim + self.N_STATS, hidden), nn.GELU(),
                                                nn.Linear(hidden, dim)) for _ in self.scales])
        # the mix over the scales, recorded; a single scale is a weight of one and no free parameter
        self.scale_logits = nn.Parameter(torch.zeros(len(self.scales))) if self.multi_scale else None

    def scale_mix(self) -> torch.Tensor:
        """The learned softmax over the scales (``[1.0]`` when the model is single-scale)."""
        if self.scale_logits is None:
            return torch.ones(1, device=self.proj[0].weight.device)
        return torch.softmax(self.scale_logits, dim=0)

    def forward(self, gathered: list[torch.Tensor], moments: list[torch.Tensor],
                counts: list[torch.Tensor]) -> torch.Tensor:
        """The ball contents → ``(B, N, D)``.

        ``gathered[k]`` is the block's features at the ball of scale ``k``, ``(B, N, K, D)``; ``moments[k]`` the
        eight scalars of the same ball; ``counts[k]`` its neighbour count ``(B, N)``. The masked *mean* is taken first
        and the linear projection applied to it afterwards, which is the same tensor as projecting every neighbour
        and averaging (the projection is linear) for a fraction of the work — and the gather is paid once for the
        encoder and the membership path together, which is where the operator's time goes."""
        mix = self.scale_mix()
        out = None
        for k, neigh in enumerate(gathered):
            n = counts[k].clamp(min=1).to(neigh.dtype).unsqueeze(-1)
            mean_feat = self.proj[k](neigh.sum(2) / n)
            g = self.mlp[k](torch.cat([mean_feat, moments[k]], dim=-1))
            out = g * mix[k] if out is None else out + g * mix[k]
        return out


class GeometricSliceAttention(nn.Module):
    """Physics-attention mixing two readings of the same assignment: the learned physics tokens and the geometric
    membership of a ball.

    Read A — physics tokens (Transolver's): ``logits = to_slice(x)`` projected on ``M`` slices, weighted means as
    tokens, attention among the ``M`` tokens, broadcast back. ``O(N M + M^2)``.

    Read B — geometric membership: the neighbours the ball named, attended locally (``q_i`` against ``k_j`` for
    ``j`` in the ball of ``i``, softmax over at most ``K`` keys). ``O(N K D)``, no ``N x N``.

    The geometry also enters the *slicing*: ``logits = (to_slice(x) + to_geo(g)) / temperature``, so a slice is
    allowed to follow a geometric neighbourhood and not only a feature cluster. Both the assignment term and the
    local reading are switched off together by ``use_geometry=False``, which is the ablation row "geo slicing off".
    """

    def __init__(self, dim: int, heads: int = 8, slices: int = 32, *, dropout: float = 0.0,
                 use_geometry: bool = True, use_multi_scale: bool = True, scales: tuple[float, ...] = (1.0, 2.0)):
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.h, self.dh, self.m = heads, dim // heads, slices
        self.use_geometry = bool(use_geometry)
        self.in_x = nn.Linear(dim, dim)
        self.in_fx = nn.Linear(dim, dim)
        self.to_slice = nn.Linear(self.dh, slices)
        nn.init.orthogonal_(self.to_slice.weight)
        self.temperature = nn.Parameter(torch.full((1, heads, 1, 1), 0.5))
        self.q = nn.Linear(self.dh, self.dh, bias=False)
        self.k = nn.Linear(self.dh, self.dh, bias=False)
        self.v = nn.Linear(self.dh, self.dh, bias=False)
        self.out = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(dropout))
        self.drop = nn.Dropout(dropout)
        if self.use_geometry:
            self.encoder = BallGeometryEncoder(dim, scales=scales, multi_scale=use_multi_scale)
            self.to_geo = nn.Linear(dim, slices)
            # one projection of the full width, split by head afterwards -- the standard multi-head layout
            self.geo_q = nn.Linear(dim, dim, bias=False)
            self.geo_k = nn.Linear(dim, dim, bias=False)
            self.geo_v = nn.Linear(dim, dim, bias=False)
            self.geo_gate = nn.Parameter(torch.ones(dim))                   # per channel, so the mix is legible
        else:
            self.encoder = None

    # -- read A ------------------------------------------------------------------------------------------------
    def _token_path(self, x: torch.Tensor, geo: torch.Tensor | None, mask: torch.Tensor | None) -> torch.Tensor:
        """The physics-token reading, with the padded rows taken out of it.

        Two separate things are needed, and only the first is obvious: the *logits* of a padded row are pushed to
        ``-1e4`` so no slice is preferred, and the *weights* of that row are then set to zero. Masking the logits
        alone is not enough — a row whose logits are all equal softmaxes to a uniform assignment over the slices, so
        a padded point would contribute ``1/M`` of itself to every token, and a batch padded to a common length would
        change the answer for the points that are real. (``PhysicsAttention`` in ``transolver`` masks the logits
        only; this module cannot, because the mask has to be exact for the geometry ablation to mean anything.)
        """
        B, N, _ = x.shape
        fx = self.in_fx(x).view(B, N, self.h, self.dh).transpose(1, 2)      # B h N dh
        xm = self.in_x(x).view(B, N, self.h, self.dh).transpose(1, 2)
        logits = self.to_slice(xm)                                          # B h N M
        if geo is not None:
            logits = logits + self.to_geo(geo).unsqueeze(1)                 # the geometric reading of the slice
        logits = logits / self.temperature.clamp(min=0.05)
        if mask is not None:
            logits = logits.masked_fill(~mask[:, None, :, None], -1e4)
        w = torch.softmax(logits, dim=-1)                                   # B h N M
        if mask is not None:
            w = w * mask[:, None, :, None].to(w.dtype)                      # a padded row belongs to no slice
        norm = w.sum(2)
        tok = torch.einsum("bhnm,bhnd->bhmd", w, fx) / (norm[..., None] + 1e-5)
        q, k, v = self.q(tok), self.k(tok), self.v(tok)
        att = self.drop(torch.softmax(q @ k.transpose(-1, -2) * self.dh ** -0.5, dim=-1))
        tok = att @ v
        return self.out(torch.einsum("bhmd,bhnm->bhnd", tok, w).transpose(1, 2).reshape(B, N, -1))

    # -- read B ------------------------------------------------------------------------------------------------
    def _membership_path(self, x: torch.Tensor, ball: BallNeighbourhood,
                         neigh: torch.Tensor) -> torch.Tensor:
        """Local attention over the ball the geometry named: ``q_i`` against ``k_j`` for the ``K`` neighbours.

        The neighbour features arrive gathered (the encoder already paid for them); the keys and values are
        projected in the ``(B, N, K, D)`` layout and only then split by head, so the projection never runs on a
        permuted copy."""
        B, N, D = x.shape
        K = ball.index.shape[-1]
        q = self.geo_q(x).view(B, N, self.h, self.dh).transpose(1, 2)       # B h N dh
        keys = self.geo_k(neigh).view(B, N, K, self.h, self.dh).permute(0, 3, 1, 2, 4)     # B h N K dh
        vals = self.geo_v(neigh).view(B, N, K, self.h, self.dh).permute(0, 3, 1, 2, 4)
        scores = torch.einsum("bhnd,bhnkd->bhnk", q, keys) * self.dh ** -0.5
        scores = scores.masked_fill(~ball.keep[:, None], -1e4)
        weights = self.drop(torch.softmax(scores, dim=-1))                  # over at most K keys, never N
        y = torch.einsum("bhnk,bhnkd->bhnd", weights, vals)
        return y.transpose(1, 2).reshape(B, N, D)

    def forward(self, x: torch.Tensor, balls: list[BallNeighbourhood] | None,
                gathered: list[torch.Tensor] | None, moments: list[torch.Tensor] | None,
                counts: list[torch.Tensor] | None, mask: torch.Tensor | None = None, *,
                measure_cost: bool = False) -> tuple[torch.Tensor, dict]:
        """Returns the mixed attention output and the diagnostics of this call.

        The three readings are timed separately when ``measure_cost`` is set: the geometry encoder (which turns the
        ball into a descriptor), the physics-token path (the slice attention), and the membership path (the local
        attention). A single number for the forward would hide which of the three the geometry made expensive."""
        diag: dict = {}
        geo = None
        if self.encoder is not None and gathered is not None:
            t0 = time.perf_counter() if measure_cost else 0.0
            geo = self.encoder(gathered, moments, counts)
            diag["scale_mix"] = self.encoder.scale_mix().detach()
            diag["ball_mean_neighbours"] = torch.stack([c.to(x.dtype).mean() for c in counts]).detach()
            diag["ball_empty_fraction"] = torch.stack([(c == 0).to(x.dtype).mean() for c in counts]).detach()
            if measure_cost:
                diag["cost_geometry_encoder_s"] = time.perf_counter() - t0
        t0 = time.perf_counter() if measure_cost else 0.0
        y_tokens = self._token_path(x, geo, mask)
        if measure_cost:
            diag["cost_token_path_s"] = time.perf_counter() - t0
        if self.encoder is None or gathered is None or balls is None:
            return y_tokens, diag
        t0 = time.perf_counter() if measure_cost else 0.0
        y_members = self._membership_path(x, balls[-1], gathered[-1])      # the widest scale: most neighbours
        if mask is not None:                                                # a padded node answers nothing
            y_members = y_members * mask.unsqueeze(-1).to(y_members.dtype)
        y = y_tokens + self.geo_gate * y_members
        if measure_cost:
            diag["cost_membership_path_s"] = time.perf_counter() - t0
        diag["geo_gate_abs_mean"] = self.geo_gate.detach().abs().mean()
        return y, diag


class GeoTransolverBlock(nn.Module):
    """Pre-norm geometry-aware attention followed by the usual point-wise MLP.

    The neighbours are gathered from the block's own normalised input — once per scale, shared by the geometry
    encoder and the membership path, which is what keeps the second reading nearly free once the first is paid for.
    """

    def __init__(self, dim: int, heads: int, slices: int, mlp_ratio: int = 2, dropout: float = 0.0, *,
                 use_geometry: bool = True, use_multi_scale: bool = True, scales: tuple[float, ...] = (1.0, 2.0)):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = GeometricSliceAttention(dim, heads, slices, dropout=dropout, use_geometry=use_geometry,
                                            use_multi_scale=use_multi_scale, scales=scales)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(dim * mlp_ratio, dim))

    def forward(self, x: torch.Tensor, balls: list[BallNeighbourhood] | None,
                moments: list[torch.Tensor] | None, mask: torch.Tensor | None = None, *,
                measure_cost: bool = False) -> tuple[torch.Tensor, dict]:
        xn = self.n1(x)
        gathered = counts = None
        if balls is not None:
            gathered = [b.gather(xn) for b in balls]
            counts = [b.counts for b in balls]
        y, diag = self.attn(xn, balls, gathered, moments, counts, mask, measure_cost=measure_cost)
        return x + self.mlp(self.n2(x + y)), diag


class GeoTransolver(NeuralOperatorBase):
    """Geometry-aware Transolver: ``(B, N, in_dim)`` with coordinates first → ``(B, N, out_dim)``.

    The ball queries are computed **once per forward** and shared by every block (the neighbours depend on the
    coordinates and the radius, not on the depth's features), so a deeper model does not pay the query again. That
    is also why ``last_diagnostics["cost_*"]`` is the per-layer cost of the paths and not of the query: the query is
    reported once, as its own number.
    """

    family: str = "neural_operators"
    name: str = "geo_transolver"

    def __init__(self, in_dim: int, out_dim: int, dim: int = 128, depth: int = 4, heads: int = 8,
                 slices: int = 32, mlp_ratio: int = 2, dropout: float = 0.0, *, radius: float | None = 0.1,
                 scales: tuple[float, ...] = (1.0, 2.0), max_neighbours: int = 16, chunk_size: int | None = 512,
                 use_geometry: bool = True, use_multi_scale: bool = True, pos_dim: int = 3,
                 measure_cost: bool = False):
        super().__init__()
        if pos_dim < 1 or pos_dim > in_dim:
            raise ValueError(f"pos_dim={pos_dim} does not fit in in_dim={in_dim}")
        self.pos_dim = int(pos_dim)
        self.radius = radius
        self.scales = (1.0,) if not use_multi_scale else tuple(float(s) for s in scales) or (1.0,)
        self.max_neighbours = int(max_neighbours)
        self.chunk_size = chunk_size
        self.use_geometry = bool(use_geometry)
        self.measure_cost = bool(measure_cost)
        self.embed = nn.Sequential(nn.Linear(in_dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
        self.placeholder = nn.Parameter(torch.randn(dim) / dim)
        self.blocks = nn.ModuleList([GeoTransolverBlock(dim, heads, slices, mlp_ratio, dropout,
                                                        use_geometry=use_geometry,
                                                        use_multi_scale=use_multi_scale, scales=self.scales)
                                     for _ in range(depth)])
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, out_dim))
        self.last_diagnostics: dict = {}

    # -- the query, once per forward --------------------------------------------------------------------------
    def geometry_balls(self, pos: torch.Tensor, radius=None, mask: torch.Tensor | None = None,
                       *, measure: bool = False) -> tuple[list[BallNeighbourhood], dict]:
        """The ball of every node at every scale, plus the diagnostics of the query itself."""
        r = self.radius if radius is None else radius
        if r is None:
            raise ValueError("no radius: pass radius= to the constructor or to forward")
        t0 = time.perf_counter() if measure else 0.0
        base = _as_radius(r, like=pos)                                     # (B, N) when a scalar was given
        balls = [ball_query(pos, pos, base * float(s), max_neighbours=self.max_neighbours,
                            chunk_size=self.chunk_size, valid=mask) for s in self.scales]
        diag = {"radius": float(torch.as_tensor(r, dtype=torch.float32).mean()),
                "scales": torch.tensor(self.scales)}
        if measure:
            diag["cost_ball_query_s"] = time.perf_counter() - t0
        return balls, diag

    def forward(self, x: torch.Tensor, *, positions: torch.Tensor | None = None, radius=None,
                mask: torch.Tensor | None = None, part_ids: torch.Tensor | None = None,
                y_true: torch.Tensor | None = None, return_loss: bool = False) -> OperatorOutput:
        """``x`` holds the coordinates in its first ``pos_dim`` channels; ``positions=`` overrides them.

        ``part_ids`` is accepted so that the arena's batch contract can be handed over unchanged; the operator reads
        the part as features (one-hot channels of ``x``), never as a neighbourhood restriction, and the ids are kept
        only for the diagnostics."""
        B, N, _ = x.shape
        pos = x[..., :self.pos_dim] if positions is None else positions
        h = self.embed(x) + self.placeholder
        if self.use_geometry:
            balls, diag_query = self.geometry_balls(pos, radius, mask, measure=self.measure_cost)
            moments = [_masked_moments(b, pos) for b in balls]              # depends on the ball only: paid once
        else:
            balls, moments, diag_query = None, None, {}                     # a model that reads no geometry pays none
        scale_mix, neighbours, empty = [], [], []
        costs: dict[str, list[float]] = {}
        for blk in self.blocks:
            h, diag = blk(h, balls, moments, mask, measure_cost=self.measure_cost)
            if "scale_mix" in diag:
                scale_mix.append(diag["scale_mix"])
                neighbours.append(diag["ball_mean_neighbours"])
                empty.append(diag["ball_empty_fraction"])
            for key, value in diag.items():
                if key.startswith("cost_"):
                    costs.setdefault(key, []).append(float(value))
        y = self.head(h)
        diagnostics = {**diag_query}
        if scale_mix:
            diagnostics["scale_mix"] = torch.stack(scale_mix).mean(0)
            diagnostics["ball_mean_neighbours"] = torch.stack(neighbours).mean(0)
            diagnostics["ball_empty_fraction"] = torch.stack(empty).mean(0)
        if self.measure_cost:
            for key, values in costs.items():                               # summed over the blocks: the forward's cost
                diagnostics[key] = float(sum(values))
        if part_ids is not None:
            diagnostics["part_ids_seen"] = int(part_ids.max().item()) + 1 if part_ids.numel() else 0
        self.last_diagnostics = diagnostics
        losses = {}
        if return_loss and y_true is not None:
            losses["mse"] = self.mse(y, y_true)
            losses["total"] = losses["mse"]
        return OperatorOutput(y=y, losses=losses,
                              extras={"diagnostics": diagnostics} if diagnostics else {})
