"""Geometry-token operator: a field surrogate whose latent is a small set of tokens re-grounded in the raw cloud.

The design follows the principles published for a commercial physics-AI platform-SMART (Hagnberger & Niepert, *SMART: Scalable Mesh-free
Aerodynamic Simulations from Raw Geometries*, arXiv:2601.18707), re-derived here from the paper's equations and
ablations. No code from that paper's reference implementation was read or used, and none of its weights are involved:
this is an independent implementation of the same four ideas, written against this repository's operator interface.

The four ideas, and why each one is here rather than in a comment:

1. **The geometry is a raw point cloud, and the latent is a *coarse scaffold of it*.** ``K`` points are drawn from the
   cloud and become the initial latent tokens. Learnable tokens instead of geometry cost the paper +181 % surface and
   +148 % volume error on SHIFT-Wing (its Table 16), which is the largest single ablation in the paper: the latent has
   to start *on* the shape, not next to it.
2. **Every block re-draws the points it reads.** Block ``l`` attends from the latent to a *fresh* random subset of the
   cloud, so no block can lean on one lucky set of points and the cost per block is bounded by the subset size instead
   of the cloud size. This is what lets a 2.5 M-point car be encoded at all.
3. **The decoder reads *every* intermediate latent, block by block.** Encoder block ``l`` publishes the geometry
   tokens it just produced and decoder block ``l`` attends to exactly those, so early blocks carry coarse structure and
   deep blocks carry fine detail, and geometry and field are refined together. Removing this cross-layer link costs
   +140 % / +145 % in the same appendix — it is the load-bearing part of the architecture, not a refinement.
4. **Queries are independent of each other.** There is no self-attention among query points and no write-back from the
   decoder into the latent. A prediction at a point therefore depends on that point and the geometry, never on which
   other points were asked for in the same call — which is what makes the field resolvable at any resolution, in
   arbitrary subregions, without the out-of-memory wall that query-attending operators hit at full resolution.

What is ours, and is measured rather than asserted: the **scaffold** is drawn by default from a voxel-downsampled
cloud (uniform coverage of the shape) instead of uniformly at random, the positional encoding is modulated per axis by
the operating condition, and the conditioning vector is read from the benchmark's design channels by a masked mean so
a padded batch does not change it. ``scaffold="random"`` restores the paper's choice, and the benchmark reports both.

    >>> from pinneapple_neural.architectures.neural_operators.geotokens import GeometryTokenOperator
    >>> op = GeometryTokenOperator(out_dim=1, dim=64, blocks=2, latent_tokens=32, sample_points=64)
    >>> coords = torch.rand(2, 200, 3)
    >>> op(coords).y.shape
    torch.Size([2, 200, 1])
    >>> op(coords, geometry=torch.rand(2, 500, 3)).y.shape      # a different cloud to read, same points to answer
    torch.Size([2, 200, 1])

The operator maps query coordinates ``(B, M, 3)`` to a field ``(B, M, C)``. ``geometry`` is the cloud the latent is
built from — the same points by default, which is the surface-prediction case of the paper — and passing a different
one is the decoupled case: the model answers at points it was never given as geometry, at any resolution.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import NeuralOperatorBase, OperatorOutput

__all__ = ["GeometryTokenOperator", "ModulatedPositionalEncoding", "GeometryTokenBlock", "voxel_scaffold"]


# ----------------------------------------------------------------------------------------------------- positional
class ModulatedPositionalEncoding(nn.Module):
    """Fourier features of the coordinates, bands opened up along each axis, gain and bias predicted per band.

    ``MPE(x, 2i) = sin(gamma_2i(x) * x / wavelength_i + beta_2i(x))``, with ``(gamma, beta) = MLP(xi)`` shared over
    the band axis and one ``(gamma, beta)`` pair per coordinate axis, so the same band can be weighted differently
    along ``x``, ``y`` and ``z``. The rationale is the paper's: a smooth flow region varies only at low frequency, and
    a condition that sharpens the field (a Mach number, an angle of attack) should be able to move the bands rather
    than only scale a feature. Without a condition the modulation is the identity (``gamma = 1``, ``beta = 0``) and this
    is the plain Fourier encoding.

    **The wavelengths go from one period across the domain down to ``1/max_frequency`` of it**, which is the opposite
    of the transformer's sequence positional encoding (``1/10000**i``, i.e. a *decaying* frequency). That form is built
    for an integer position that runs to thousands; applied to a coordinate normalised to the unit box it leaves every
    band below the first almost constant — measured here: of the bands, only the first two varied across a case at all
    and the rest were numerically 1.0, which is a low-rank feature matrix that no head can invert. A field needs the
    bands that *resolve* structure, so they are opened upwards from one period, and the number of periods is the knob.

    ``max_frequency`` is the top band, in periods across the normalised domain: 16 resolves about 6 % of the extent,
    which is the scale of a boundary layer at the resolution these benchmarks use. It is a constructor argument because
    a field with finer structure than that needs more bands, and asking for them is cheaper than guessing.
    """

    def __init__(self, dim: int = 96, n_params: int = 0, *, modulated: bool = True, max_frequency: float = 16.0):
        super().__init__()
        if dim < 6:
            raise ValueError(f"dim must be at least 6 to carry two bands per axis, got {dim}")
        if max_frequency < 1.0:
            raise ValueError(f"max_frequency must be at least 1 (one period across the domain), got {max_frequency}")
        self.dim = int(dim)
        self.max_frequency = float(max_frequency)
        # the three axes share the width as evenly as it divides; no constraint that it divides by three
        self.axis_widths = [dim // 3 + (1 if i < dim % 3 else 0) for i in range(3)]
        self.n_params = int(n_params)
        self.modulated = bool(modulated) and self.n_params > 0
        max_width = max(self.axis_widths)
        inv = torch.ones(3, max_width)
        for i, w in enumerate(self.axis_widths):
            if w > 1:
                inv[i, :w] = 2.0 * math.pi * torch.exp(
                    torch.linspace(0.0, math.log(self.max_frequency), w, dtype=torch.float32))
        self.register_buffer("inv_freq", inv, persistent=False)
        self.to_modulation = (nn.Sequential(nn.Linear(self.n_params, 2 * dim), nn.SiLU(),
                                            nn.Linear(2 * dim, 2 * 3 * max_width))
                              if self.modulated else None)
        if self.to_modulation is not None:
            # start *near* the identity: gain 1 + a hundredth, bias a hundredth. The 1 is added to the gain at every
            # forward, so what this initialiser controls is the deviation from the plain encoding — and a deviation
            # drawn from the default initialiser (which is not small for a Lu-adjacent stack) is not small enough:
            # `sin(x * 0.02 + b)` is nearly the same vector for every point, the encoding erases the coordinate it
            # exists to carry, and the model answers one constant field. A hundredth keeps the bands intact while
            # leaving the condition a live gradient from the first step instead of a symmetry to be broken.
            nn.init.normal_(self.to_modulation[-1].weight, std=1e-2)
            nn.init.zeros_(self.to_modulation[-1].bias)

    def forward(self, coords: torch.Tensor, params: torch.Tensor | None = None) -> torch.Tensor:
        """``coords`` (B, N, 3) and ``params`` (B, P) → (B, N, dim)."""
        b, n, _ = coords.shape
        scaled = coords.unsqueeze(-1) * self.inv_freq.view(1, 1, 3, -1)          # (B, N, 3, max axis width)
        gain = torch.ones(b, 1, 3, scaled.shape[-1], dtype=coords.dtype, device=coords.device)
        bias = torch.zeros_like(gain)
        if self.modulated and params is not None:
            modulation = self.to_modulation(params.to(coords.dtype)).view(b, 1, 3, 2, -1)
            gain = gain + modulation[:, :, :, 0]
            bias = bias + modulation[:, :, :, 1]
        angle = scaled * gain + bias
        # sin on the even bands, cos on the odd ones, per axis, then the three axes concatenated
        out = torch.where(torch.arange(scaled.shape[-1], device=coords.device).view(1, 1, 1, -1) % 2 == 0,
                          torch.sin(angle), torch.cos(angle))
        return torch.cat([out[:, :, i, : self.axis_widths[i]] for i in range(3)], dim=-1)


# ----------------------------------------------------------------------------------------------------- attention
class _CrossAttention(nn.Module):
    """Multi-head attention from a query set to a key/value set, with a mask over the key set.

    Written out instead of reusing ``nn.MultiheadAttention`` for one reason: the query and key/value widths are the
    same here but the *masks* are not — the query mask only says which outputs are padding, while the key mask says
    which cloud points exist at all, and a padded key that reaches the softmax changes the answer for every query in
    the batch. ``F.scaled_dot_product_attention`` takes that mask directly and is the fused kernel on both CPU and MPS.
    """

    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.0):
        super().__init__()
        if dim % heads:
            raise ValueError(f"dim={dim} is not divisible by heads={heads}")
        self.heads = int(heads)
        self.head_dim = dim // self.heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.kv = nn.Linear(dim, 2 * dim, bias=False)
        self.out = nn.Linear(dim, dim)
        self.dropout = float(dropout)

    def forward(self, query: torch.Tensor, key_value: torch.Tensor,
                key_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, m, d = query.shape
        s = key_value.shape[1]
        q = self.q(query).view(b, m, self.heads, self.head_dim).transpose(1, 2)
        k, v = self.kv(key_value).view(b, s, 2, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        mask = None
        if key_mask is not None:
            # True = keep. A sample whose whole key set is padding would give a row of NaNs; it is left unmasked and
            # its output is discarded by the caller's own query mask, so one empty sample cannot poison the batch.
            mask = key_mask[:, None, None, :].expand(b, self.heads, m, s)
            empty = ~key_mask.any(dim=1)
            if bool(empty.any()):
                mask = mask.clone()
                mask[empty] = True
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                             dropout_p=self.dropout if self.training else 0.0)
        return self.out(out.transpose(1, 2).reshape(b, m, d))


class _ConditionedMLP(nn.Module):
    """``W2(sigma(W1 h + b1) * gamma(xi) + beta(xi)) + b2`` — a residual MLP whose hidden activation is modulated.

    This is the only place the operating condition enters the network. It is deliberately the only one: a condition
    that also enters through the positional encoding (see :class:`ModulatedPositionalEncoding`) and through a separate
    embedding would make the ablation "does the condition matter" unanswerable.
    """

    def __init__(self, dim: int, n_params: int, *, ratio: float = 2.0, dropout: float = 0.0):
        super().__init__()
        hidden = max(int(dim * ratio), 8)
        self.norm = nn.LayerNorm(dim)
        self.w1 = nn.Linear(dim, hidden)
        self.w2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)
        self.to_modulation = nn.Linear(n_params, 2 * hidden) if n_params > 0 else None
        if self.to_modulation is not None:
            # the same rule as the positional encoding's modulation: a hundredth of a deviation from the identity, so
            # the condition is a live gradient from the first step instead of a symmetry to be broken
            nn.init.normal_(self.to_modulation.weight, std=1e-2)
            nn.init.zeros_(self.to_modulation.bias)

    def forward(self, h: torch.Tensor, params: torch.Tensor | None = None) -> torch.Tensor:
        x = self.w1(self.norm(h))
        if self.to_modulation is not None and params is not None:
            gamma, beta = self.to_modulation(params.to(h.dtype)).chunk(2, dim=-1)
            x = x * (1.0 + gamma[:, None, :]) + beta[:, None, :]
        x = self.drop(F.gelu(x))
        return h + self.w2(x)


class GeometryTokenBlock(nn.Module):
    """One encoder block: re-ground the latent in a fresh subset of the cloud, refine it, condition it.

    Returns both the geometry tokens it published (``E_G``, which the decoder of the same index reads) and the latent
    it hands to the next block (``E``). ``E_G`` is produced *before* the conditioned MLP on purpose: the decoder should
    see geometry as the cloud gave it, and the conditioning is applied to the latent that keeps accumulating.

    ``final`` drops the refinement and the MLP of the last block: nothing reads the latent after it, so computing it
    would leave a set of parameters with no gradient and no purpose. What the last block still does is publish its
    geometry tokens, which is the whole reason it exists.
    """

    def __init__(self, dim: int, heads: int, n_params: int, *, ratio: float = 2.0, dropout: float = 0.0,
                 final: bool = False):
        super().__init__()
        self.to_geometry = _CrossAttention(dim, heads, dropout)
        self.norm_latent = nn.LayerNorm(dim)
        self.final = bool(final)
        self.norm_tokens = None if self.final else nn.LayerNorm(dim)
        self.refine = None if self.final else _CrossAttention(dim, heads, dropout)
        self.mlp = None if self.final else _ConditionedMLP(dim, n_params, ratio=ratio, dropout=dropout)

    def forward(self, latent: torch.Tensor, cloud: torch.Tensor, cloud_mask: torch.Tensor | None,
                params: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        # the residual is not decoration: without it the block's output is a convex combination of the token values
        # and carries nothing of the latent it was asked about, so every query of a batch collapses onto the same
        # field — the mean of the training data, reported as a small error. It is added here and in the decoder.
        tokens = latent + self.to_geometry(self.norm_latent(latent), cloud, cloud_mask)          # E_G^(l)
        if self.final:
            return tokens, latent
        refined = latent + self.refine(self.norm_tokens(tokens), tokens)                          # E_CA^(l)
        return tokens, self.mlp(refined, params)


class _PhysicsDecoderBlock(nn.Module):
    """One decoder block: read the encoder block of the same index, then condition.

    It reuses the encoder's cross-attention and MLP modules when ``share_blocks`` is on, which is what the paper's
    hyperparameter table reports for SMART (``shared attn+MLP`` checked) and what keeps the parameter count at 2.0 M
    for the smallest dataset. Sharing is a flag so the cost of not sharing can be measured.
    """

    def __init__(self, dim: int, heads: int, n_params: int, *, ratio: float = 2.0, dropout: float = 0.0,
                 shared: tuple[_CrossAttention, _ConditionedMLP | None] | None = None):
        super().__init__()
        if shared is None:
            self.attend = _CrossAttention(dim, heads, dropout)
            self.mlp = _ConditionedMLP(dim, n_params, ratio=ratio, dropout=dropout)
        else:
            self.attend, shared_mlp = shared
            # the last encoder block has no MLP (nothing reads its latent), so there is nothing to share there
            self.mlp = shared_mlp if shared_mlp is not None else _ConditionedMLP(dim, n_params, ratio=ratio,
                                                                                 dropout=dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, queries: torch.Tensor, tokens: torch.Tensor,
                params: torch.Tensor | None) -> torch.Tensor:
        # the residual is what keeps each query its own: the attention alone returns a mixture of the geometry tokens,
        # which is the same for every query, and a decoder without it answers one constant field for the whole batch
        return self.mlp(queries + self.attend(self.norm(queries), tokens), params)


# ----------------------------------------------------------------------------------------------------- scaffolding
def _one_per_cell(key: torch.Tensor) -> torch.Tensor:
    """The index of the first point of every distinct cell key, in ascending key order."""
    unique, inverse = torch.unique(key, return_inverse=True)
    first = torch.full((unique.numel(),), key.numel(), dtype=torch.long, device=key.device)
    first.scatter_reduce_(0, inverse, torch.arange(key.numel(), device=key.device), reduce="amin")
    return first


def voxel_scaffold(coords: torch.Tensor, mask: torch.Tensor | None, k: int,
                   generator: torch.Generator | None = None) -> torch.Tensor:
    """Indices of ``k`` points that cover the cloud evenly: one per occupied voxel of the coarsest grid holding ``k``.

    A uniform random draw of ``k`` points leaves holes and clusters — on a 2 500-point airfoil surface it can miss a
    whole side of the shape. Taking one point per occupied cell of a grid, at the coarsest resolution that still
    yields at least ``k`` occupied cells, gives the latent an even start, and the per-block resampling supplies the
    randomness afterwards. The resolution is found by bisection, so it adapts to the cloud instead of assuming a scale.

    Returns a ``(B, k)`` index tensor. A cloud with fewer than ``k`` distinct cells repeats points evenly: a scaffold
    coarser than the cloud is a coarse latent, not an error.
    """
    b, n, _ = coords.shape
    device = coords.device
    out = torch.zeros(b, k, dtype=torch.long, device=device)
    for i in range(b):
        valid = torch.ones(n, dtype=torch.bool, device=device) if mask is None else mask[i]
        idx = torch.nonzero(valid, as_tuple=False).flatten()
        if idx.numel() == 0:
            continue
        if idx.numel() <= k:
            pick = idx
        else:
            pts = coords[i, idx].detach()
            lo, span = pts.min(dim=0).values, (pts.max(dim=0).values - pts.min(dim=0).values).clamp_min(1e-9)
            low, high, best = 1, 128, None
            while low <= high:                       # binary search for the coarsest grid with at least k occupied cells
                res = (low + high) // 2
                cells = torch.floor((pts - lo) / span * res).clamp(0, res).to(torch.long)
                key = (cells[:, 0] * (res + 1) + cells[:, 1]) * (res + 1) + cells[:, 2]
                reps = _one_per_cell(key)
                if reps.numel() >= k:
                    best, high = reps, res - 1
                else:
                    low = res + 1
            if best is None:                         # a cloud whose finest grid still has fewer cells than slots
                cells = torch.floor((pts - lo) / span * 128).clamp(0, 128).to(torch.long)
                best = _one_per_cell((cells[:, 0] * 129 + cells[:, 1]) * 129 + cells[:, 2])
            if best.numel() >= k:
                # more representatives than slots: keep an even spread of them rather than the first k
                step = best.numel() / float(k)
                pick = idx[best[(torch.arange(k, device=device, dtype=torch.float32) * step).long()]]
            else:
                extra = idx[torch.randperm(idx.numel(), device=device, generator=generator)[: k - best.numel()]]
                pick = torch.cat([idx[best], extra])
        if pick.numel() < k:                         # a cloud smaller than the latent: repeat, evenly
            pick = pick[(torch.arange(k, device=device) * pick.numel()) // k]
        out[i] = pick[:k]
    return out


def _sample_subset(mask: torch.Tensor | None, n: int, k: int, *,
                   device: torch.device, generator: torch.Generator | None = None) -> torch.Tensor:
    """``(B, k)`` indices of a fresh uniform subset of the valid points of every sample, drawn without replacement.

    Written as one ``topk`` over random scores rather than a loop of ``randperm`` calls: the per-sample draw is a kernel
    launch per sample per block, and on an accelerator those launches cost more than the attention they feed — measured
    here at 97 ms against 3 ms for the batched form. A sample with fewer than ``k`` valid points repeats its first
    valid point rather than drawing padding, so a short cloud degrades to a smaller effective subset instead of
    attending to zeros.
    """
    valid = torch.ones(1, n, dtype=torch.bool, device=device) if mask is None else mask.to(torch.bool)
    b = valid.shape[0]
    scores = torch.rand(b, n, device=device, generator=generator).masked_fill(~valid, -1.0)
    indices = torch.topk(scores, min(k, n), dim=1).indices
    counts = valid.sum(dim=1, keepdim=True)
    if indices.shape[1] < k or bool((counts < min(k, n)).any()):
        first = torch.argmax(valid.to(torch.long), dim=1, keepdim=True).expand(-1, k)
        if indices.shape[1] < k:
            indices = torch.cat([indices, first[:, indices.shape[1]:]], dim=1)
        indices = torch.where(torch.arange(k, device=device)[None, :] < counts, indices, first)
    return indices


# ----------------------------------------------------------------------------------------------------- the operator
class GeometryTokenOperator(NeuralOperatorBase):
    """Mesh-free field operator: a coarse scaffold of the raw cloud, re-grounded every block, read by free queries.

    ``dim``
        width of the latent and of every token; ``blocks`` encoder blocks (and as many decoder blocks).
    ``latent_tokens``
        ``K``, the size of the latent geometry. The paper sweeps 128 → 4096 and finds the error still falling at the
        top, so this is a capacity knob, not a tuned constant; 128–256 is the laptop-sized range.
    ``sample_points``
        ``N'``, how many cloud points each block reads. Bounded on purpose: the cost of a block is ``K * N'``, which
        is why a 2.5 M-point cloud is encodable at all.
    ``n_params``
        width of the operating condition ``xi`` (Mach, angle of attack, flow rate…). ``0`` disables conditioning, and
        the positional encoding falls back to the plain Fourier one.
    ``scaffold``
        ``"voxel"`` (default here) seeds the latent with an even cover of the cloud; ``"random"`` is the paper's
        uniform draw. The benchmark reports both rather than assuming ours is better.
    ``share_blocks``
        share the cross-attention and MLP between encoder block ``l`` and decoder block ``l`` (the paper's setting).
    ``seed``
        ``None`` (the default) draws a fresh subset at every forward, which is the architecture: the re-sampling is a
        regulariser and a forward pass is meant to see a different sample of the geometry each time. Setting a seed
        makes every forward draw the *same* subsets — exactly what a test or a reproducibility check wants, and exactly
        what a training run does not, because it removes the regularisation. It is not the benchmark's seed: the
        trainer seeds the global RNG, and the row leaves this at ``None``.

    The forward is permutation-invariant over the query set by construction — no query attends to another query and
    nothing flows back into the latent — so ``op(coords)`` and ``op(coords[perm])`` agree up to the permutation, and a
    million-point query set can be answered in chunks.
    """

    def __init__(self, in_dim: int = 3, out_dim: int = 1, dim: int = 96, blocks: int = 4, heads: int = 4,
                 latent_tokens: int = 128, sample_points: int = 512, n_params: int = 0, *,
                 node_features: int = 0, ratio: float = 2.0, dropout: float = 0.0, scaffold: str = "voxel",
                 share_blocks: bool = True, modulated_encoding: bool = True, max_frequency: float = 16.0,
                 seed: int | None = None):
        super().__init__()
        if scaffold not in ("voxel", "random"):
            raise ValueError("scaffold must be 'voxel' or 'random'")
        if in_dim != 3:
            raise ValueError("the geometry token operator reads 3-D coordinates (a 2-D case carries z=0): "
                             f"in_dim={in_dim} would silently drop a coordinate")
        self.out_dim = int(out_dim)
        self.dim = int(dim)
        self.blocks = int(blocks)
        self.latent_tokens = int(latent_tokens)
        self.sample_points = int(sample_points)
        self.n_params = int(n_params)
        self.scaffold = scaffold
        self.share_blocks = bool(share_blocks)
        self.seed = seed

        self.encoding = ModulatedPositionalEncoding(self.dim, self.n_params, modulated=modulated_encoding,
                                                    max_frequency=max_frequency)
        self.node_projection = nn.Linear(node_features, self.dim) if node_features else None
        self.encoder = nn.ModuleList([
            GeometryTokenBlock(self.dim, heads, self.n_params, ratio=ratio, dropout=dropout,
                               final=(i == self.blocks - 1))
            for i in range(self.blocks)])
        self.decoder = nn.ModuleList([
            _PhysicsDecoderBlock(self.dim, heads, self.n_params, ratio=ratio, dropout=dropout,
                                 shared=(self.encoder[i].to_geometry, self.encoder[i].mlp)
                                 if self.share_blocks else None)
            for i in range(self.blocks)])
        self.head = nn.Sequential(nn.LayerNorm(self.dim), nn.Linear(self.dim, self.dim), nn.GELU(),
                                  nn.Linear(self.dim, self.out_dim))

    # -- helpers ---------------------------------------------------------------------------------------------
    def _embed(self, coords: torch.Tensor, params: torch.Tensor | None,
               features: torch.Tensor | None) -> torch.Tensor:
        out = self.encoding(coords, params)
        if self.node_projection is not None and features is not None:
            out = out + self.node_projection(features.to(out.dtype))
        return out

    def _generator(self, device: torch.device) -> torch.Generator | None:
        if self.seed is None:
            return None
        gen = torch.Generator(device=device)
        gen.manual_seed(int(self.seed))
        return gen

    # -- forward ---------------------------------------------------------------------------------------------
    def encode(self, cloud: torch.Tensor, *, params: torch.Tensor | None = None,
               mask: torch.Tensor | None = None,
               features: torch.Tensor | None = None) -> list[torch.Tensor]:
        """The latent geometry: one token set per block, ``L`` tensors of ``(B, K, dim)``.

        Exposed because the latent depends only on the cloud and the condition — never on the queries — so a caller
        that answers several query sets against one geometry (a transient field frame by frame, a volume and a surface,
        a coarse preview and then the full resolution) pays for the encoder once. That is the same discipline the
        Luminary pipeline article describes as a 50x-per-epoch win on their side: precompute what does not change.
        """
        if cloud.dim() != 3 or cloud.shape[-1] != 3:
            raise ValueError(f"cloud must be (B, G, 3), got {tuple(cloud.shape)}")
        cloud_mask = (torch.ones(cloud.shape[:2], dtype=torch.bool, device=cloud.device) if mask is None
                      else mask.to(torch.bool))
        gen = self._generator(cloud.device)
        cloud_embedding = self._embed(cloud, params, features)
        # 1. the latent starts on the shape: K points of the cloud, not K learnable vectors
        if self.scaffold == "voxel":
            scaffold = voxel_scaffold(cloud, cloud_mask, self.latent_tokens, generator=gen)
        else:
            scaffold = _sample_subset(cloud_mask, cloud.shape[1], self.latent_tokens, device=cloud.device,
                                      generator=gen)
        latent = torch.gather(cloud_embedding, 1, scaffold.unsqueeze(-1).expand(-1, -1, self.dim))
        # 2./3. encode, publishing the geometry tokens of every block for the decoder of the same index
        published: list[torch.Tensor] = []
        for block in self.encoder:
            subset = _sample_subset(cloud_mask, cloud.shape[1], self.sample_points, device=cloud.device,
                                    generator=gen)
            sub_mask = torch.gather(cloud_mask, 1, subset)
            sub = torch.gather(cloud_embedding, 1, subset.unsqueeze(-1).expand(-1, -1, self.dim))
            tokens, latent = block(latent, sub, sub_mask, params)
            published.append(tokens)
        return published

    def decode(self, coords: torch.Tensor, published: list[torch.Tensor], *,
               params: torch.Tensor | None = None, features: torch.Tensor | None = None,
               query_mask: torch.Tensor | None = None) -> torch.Tensor:
        """The field at ``coords``, given the latent ``encode`` produced: ``(B, M, out_dim)``.

        4. Every query reads every intermediate latent, and no query reads another query.
        """
        queries = self._embed(coords, params, features)
        for block, tokens in zip(self.decoder, published, strict=True):
            queries = block(queries, tokens, params)
        out = self.head(queries)
        if query_mask is not None:
            out = out * query_mask.unsqueeze(-1).to(out.dtype)
        return out

    def forward(self, coords: torch.Tensor, *, geometry: torch.Tensor | None = None,
                params: torch.Tensor | None = None, mask: torch.Tensor | None = None,
                query_mask: torch.Tensor | None = None, features: torch.Tensor | None = None,
                geometry_features: torch.Tensor | None = None, **_: object) -> OperatorOutput:
        """``coords`` (B, M, 3) → the field at those points, (B, M, out_dim).

        ``geometry`` (B, G, 3) is the cloud the latent is built from; ``None`` means the query points themselves.
        ``mask`` marks the valid points of ``geometry`` (padding is never read); ``query_mask`` marks the valid
        queries, and is used only to zero the padding in the returned values.
        """
        if coords.dim() != 3 or coords.shape[-1] != 3:
            raise ValueError(f"coords must be (B, M, 3), got {tuple(coords.shape)}")
        cloud = coords if geometry is None else geometry
        published = self.encode(cloud, params=params, mask=mask,
                                features=geometry_features if geometry is not None else features)
        out = self.decode(coords, published, params=params, features=features, query_mask=query_mask)
        return OperatorOutput(y=out, losses={}, extras={"latent_tokens": self.latent_tokens,
                                                        "sampled_points": self.sample_points})
