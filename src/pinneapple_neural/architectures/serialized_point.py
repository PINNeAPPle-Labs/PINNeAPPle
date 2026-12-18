"""Independent PTv3-inspired serialized point regression (Wu et al., CVPR 2024).

Paper: https://arxiv.org/abs/2312.10035. Native PyTorch implementation, no
upstream code, weights, or sparse-convolution/runtime dependencies. It is not
checkpoint-compatible with or an exact reproduction of Point Transformer V3.
"""
from __future__ import annotations

import torch
from torch import nn

from .base import BaseModel
from .registry import ModelRegistry


def _grid(points, size):
    # 20 bits per axis fit safely in a signed int64 Morton key.
    q = torch.floor((points - points.amin(0)) / size)
    if not torch.isfinite(q).all() or torch.any(q >= (1 << 20)):
        raise ValueError("voxel_size is too small for the coordinate extent")
    return q.long()


def _order(points, grid, axes):
    # A stable lexicographic tie-break keeps distinct coordinates in the same voxel
    # consistently ordered, independent of input enumeration.
    order = torch.arange(len(points), device=points.device)
    for axis in reversed(axes):
        order = order[torch.argsort(points[order, axis], stable=True)]
    key = torch.zeros(len(points), dtype=torch.long, device=points.device)
    for bit in range(20):
        for j, axis in enumerate(axes):
            key |= ((grid[:, axis] >> bit) & 1) << (3 * bit + j)
    return order[torch.argsort(key[order], stable=True)]


class _PatchBlock(nn.Module):
    def __init__(self, width, heads, patch_size):
        super().__init__()
        self.patch_size = patch_size
        self.norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.position = nn.Sequential(nn.Linear(3, width), nn.GELU(), nn.Linear(width, width))
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width),
                                nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, h, points, grid, axes, scale):
        order = _order(points, grid, axes)
        n, width = h.shape
        k = min(self.patch_size, n)
        padded = ((n + k - 1) // k) * k
        valid = torch.arange(padded, device=h.device) < n
        # Never let a padded token serve as an attention key.
        index = order[torch.arange(padded, device=h.device).clamp(max=n-1)]
        p = points[index].reshape(-1, k, 3)
        mask = valid.reshape(-1, k)
        center = (p * mask[..., None]).sum(1, keepdim=True) / mask.sum(1)[:, None, None]
        seq = h[index].reshape(-1, k, width)
        q = self.norm(seq) + self.position((p - center) / scale)
        delta = self.attention(q, q, q, key_padding_mask=~mask, need_weights=False)[0]
        seq = seq + delta
        seq = seq + self.ff(seq)
        return seq.reshape(-1, width)[:n][torch.argsort(order)]


class SerializedPointRegressor(BaseModel):
    """Morton-order patch attention, a voxel hierarchy and per-point decoder.

    Compatible with Arena fieldbench's mask-aware set-to-set interface:
    x (B,N,3) in metres, extra (B,N,D), mask (B,N), output (B,N,out_dim).
    Training may standardise target/features through the existing trainer.
    """

    def __init__(self, *, extra_dim=0, out_dim=1, width=64, heads=4, patch_size=64,
                 voxel_size=0.01, pool_stride=4, depth=2):
        super().__init__()
        if (extra_dim < 0 or out_dim < 1 or width < 1 or heads < 1 or width % heads or
                patch_size < 1 or depth < 1 or pool_stride < 2 or
                not 0 < voxel_size < float("inf")):
            raise ValueError("invalid serialized-point model configuration")
        self.extra_dim = extra_dim
        self.out_dim = out_dim
        self.voxel_size = voxel_size
        self.pool_stride = pool_stride
        self.embed = nn.Linear(3 + extra_dim, width)
        self.fine = nn.ModuleList([_PatchBlock(width, heads, patch_size) for _ in range(depth)])
        self.coarse = nn.ModuleList([_PatchBlock(width, heads, patch_size) for _ in range(depth)])
        self.fuse = nn.Linear(2 * width, width)
        self.decode = _PatchBlock(width, heads, patch_size)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, out_dim))

    def _cloud(self, points, extra):
        grid = _grid(points, self.voxel_size)
        # Preserve real geometry scale in the embedding; serialize relative to the minimum.
        h = self.embed(torch.cat((points, extra), dim=-1))
        orders = ((0, 1, 2), (2, 1, 0), (1, 2, 0))
        for i, block in enumerate(self.fine):
            h = block(h, points, grid, orders[i % len(orders)], self.voxel_size)
        coarse_grid, inverse = torch.unique(grid // self.pool_stride, dim=0, return_inverse=True)
        n = len(coarse_grid)
        count = torch.bincount(inverse, minlength=n).to(h.dtype)[:, None]
        pooled = h.new_zeros((n, h.shape[-1])).index_add(0, inverse, h) / count
        p = points.new_zeros((n, 3)).index_add(0, inverse, points) / count
        scale = self.voxel_size * self.pool_stride
        for i, block in enumerate(self.coarse):
            pooled = block(pooled, p, coarse_grid, orders[(i+1) % len(orders)], scale)
        h = self.fuse(torch.cat((h, pooled[inverse]), dim=-1))
        return self.head(self.decode(h, points, grid, (1, 0, 2), self.voxel_size))

    def forward(self, x, *, extra=None, mask=None, time=None, **_):
        if time is not None:
            raise ValueError("this backbone is static only")
        if x.ndim != 3 or x.shape[-1] != 3:
            raise ValueError("x must be (B,N,3)")
        if extra is None and self.extra_dim == 0:
            extra = x.new_empty((*x.shape[:2], 0))
        if extra is None or extra.shape != (*x.shape[:2], self.extra_dim):
            raise ValueError("missing or incorrectly shaped conditioning features")
        if mask is None:
            mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        if mask.shape != x.shape[:2] or mask.dtype != torch.bool or not len(x):
            raise ValueError("invalid batch mask")
        outputs = []
        for p, e, m in zip(x, extra, mask, strict=True):
            if not m.any() or not torch.isfinite(p[m]).all() or not torch.isfinite(e[m]).all():
                raise ValueError("each geometry needs finite, nonempty valid points/features")
            valid = self._cloud(p[m], e[m])
            outputs.append(valid.new_zeros((len(p), self.out_dim)).index_copy(0, m.nonzero().flatten(), valid))
        return torch.stack(outputs)

    def forward_batch(self, batch):
        return self(batch["x"], extra=batch.get("extra"), mask=batch.get("mask"),
                    time=batch.get("time"))


def register_into_global():
    ModelRegistry.register(name="serialized_point_regressor", family="point_surrogates",
                           description="PTv3-inspired serialized 3D point-field regression",
                           tags=["point_cloud", "surrogate", "ptv3-inspired"],
                           input_kind="point_cloud_3d", expects=["x"], predicts=["field"])(
                               SerializedPointRegressor)
