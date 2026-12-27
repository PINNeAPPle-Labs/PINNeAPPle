"""A model based on Point Transformer V3 and adapted to structural fields, as a field-benchmark row (``ptv3``).

Adapted for PINNeAPPle by Ahmed Yassin (https://github.com/jrHoss).

The blocks are the PTv3 authors' own code (Wu et al., CVPR 2024, arXiv:2312.10035), vendored from the last MIT commit
of ``Pointcept/PointTransformerV3`` in ``pinneapple_neural.architectures._vendor.point_transformer_v3``; upstream
moved to CC BY-NC 4.0 afterwards, so it is not a package dependency. The default ``small`` width is not the published
model: it has four stages instead of five, 11 blocks instead of 22, patches of 128 points instead of 1,024 and
LayerNorm instead of BatchNorm. ``scale="paper"`` is the published architecture. Around either of them:

* PTv3 expects one point per voxel. Features are averaged per voxel, the backbone runs on the voxels, and every node
  reads its voxel's output next to its own features. ``grid_size=None`` takes the median nearest-neighbour distance.
* A transient sample is one cloud per frame, with the time encoding the other point rows use as extra features.
* Upstream draws the order of the serialization curves at random even at inference, and sizes the attention patch by
  the smallest cloud of the batch. In eval mode the order is fixed and geometries run one at a time, so a prediction
  depends neither on a random draw nor on what else is in the batch.
* Upstream normalises the embedding and the pooling layers with batch statistics, for batches of many scenes. Here a
  batch is often one geometry, whose design variables are the same at every node: batch statistics remove them in
  training and stored ones bring them back in evaluation. ``norm="layer"`` (the ``small`` width) puts LayerNorm in
  those places; ``norm="batch"`` (the ``paper`` width) is the published model, for batches of several geometries.

It needs a CUDA GPU with ``spconv`` (the wheel carries the CUDA version in its name) and ``addict``::

    pip install spconv-cu126 addict

``serialized_point_regressor`` is the repository's own PTv3-inspired model, which runs on a CPU; the two are separate.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

__all__ = ["SpconvUnavailable", "require_spconv", "PointTransformerV3Row", "PTV3_WIDTHS", "build_ptv3_specs"]


class SpconvUnavailable(RuntimeError):
    """A row built on sparse convolutions was requested without spconv, addict or a CUDA device."""


def require_spconv(row: str) -> None:
    """Raise :class:`SpconvUnavailable`, with what is missing, when ``row`` cannot run here."""
    if not torch.cuda.is_available():
        raise SpconvUnavailable(f"{row} needs a CUDA device: the sparse convolutions of spconv have no CPU kernel")
    try:
        import addict  # noqa: F401
        import spconv.pytorch  # noqa: F401
    except ImportError as exc:
        raise SpconvUnavailable(f"{row} needs spconv and addict ({exc}). Install them with: pip install spconv-cu126 "
                                "addict") from exc


#: ``paper`` is the published configuration (Wu et al., 2024); ``small`` keeps the same blocks at four stages, for
#: clouds of about a thousand nodes, where a fifth stage would pool the geometry down to a handful of points, and
#: LayerNorm in place of BatchNorm (see the module docstring). ``light`` is ``small`` with narrower channels, about the
#: size of the ``transolver`` row: what is left of the accuracy at an equal number of parameters.
PTV3_WIDTHS: dict[str, dict[str, Any]] = {
    "small": {"stride": (2, 2, 2), "enc_depths": (2, 2, 2, 2), "enc_channels": (32, 64, 128, 256),
              "enc_num_head": (2, 4, 8, 16), "enc_patch_size": (128,) * 4, "dec_depths": (1, 1, 1),
              "dec_channels": (64, 64, 128), "dec_num_head": (4, 4, 8), "dec_patch_size": (128,) * 3,
              "drop_path": 0.1, "norm": "layer"},
    "paper": {"stride": (2, 2, 2, 2), "enc_depths": (2, 2, 2, 6, 2), "enc_channels": (32, 64, 128, 256, 512),
              "enc_num_head": (2, 4, 8, 16, 32), "enc_patch_size": (1024,) * 5, "dec_depths": (2, 2, 2, 2),
              "dec_channels": (64, 64, 128, 256), "dec_num_head": (4, 4, 8, 16), "dec_patch_size": (1024,) * 4,
              "drop_path": 0.3, "norm": "batch"},
}
PTV3_WIDTHS["light"] = {**PTV3_WIDTHS["small"], "enc_channels": (16, 32, 48, 48), "enc_num_head": (1, 2, 3, 3),
                        "dec_channels": (32, 32, 48), "dec_num_head": (2, 2, 3)}


def _layer_norm(module: nn.Module) -> None:
    """Put a LayerNorm of the same width in the place of every BatchNorm1d."""
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm1d):
            setattr(module, name, nn.LayerNorm(child.num_features))
        else:
            _layer_norm(child)


@torch.no_grad()
def _spacing(points: torch.Tensor) -> torch.Tensor:
    """Median distance to the nearest distinct point."""
    if len(points) < 2:
        return points.new_tensor(1.0)
    nearest = []
    for chunk in points.split(1024):
        d = torch.cdist(chunk, points, compute_mode="donot_use_mm_for_euclid_dist")
        nearest.append(d.masked_fill(d == 0, float("inf")).amin(1))
    d = torch.cat(nearest)
    d = d[torch.isfinite(d)]
    return d.median() if len(d) else points.new_tensor(1.0)


@torch.no_grad()
def _voxels(points: torch.Tensor, grid_size: float | None) -> tuple[torch.Tensor, torch.Tensor]:
    """Integer voxel coordinates (V, 3), sorted, and the voxel of every point (N,)."""
    size = _spacing(points) if grid_size is None else grid_size
    # round, not floor: the nodes of a structured mesh sit on multiples of the spacing, where floor is a coin toss
    cell = torch.round((points - points.amin(0)) / size)
    if not torch.isfinite(cell).all() or cell.amax() >= 2 ** 16:
        raise ValueError("grid_size is too small for the extent of the geometry (PTv3 serializes 16 bits per axis)")
    return torch.unique(cell.int(), dim=0, return_inverse=True)


def _voxel_mean(values: torch.Tensor, inverse: torch.Tensor, n: int) -> torch.Tensor:
    count = torch.bincount(inverse, minlength=n).to(values.dtype)[:, None]
    return values.new_zeros((n, values.shape[1])).index_add(0, inverse, values) / count


class PointTransformerV3Row(nn.Module):
    """PTv3 behind the benchmark interface: (B, N, 3) -> (B, N, out_dim), or (B, T, N, out_dim) with ``time``."""

    row = "ptv3"
    widths = PTV3_WIDTHS

    @staticmethod
    def make_backbone(**config) -> nn.Module:
        require_spconv("ptv3")
        from pinneapple_neural.architectures._vendor.point_transformer_v3.model import (
            PointTransformerV3,
        )

        return PointTransformerV3(enable_flash=False, **config)

    def __init__(self, *, in_dim: int = 3, out_dim: int = 1, extra_dim: int = 0, time_dim: int = 0,
                 grid_size: float | None = None, **config):
        super().__init__()
        if grid_size is not None and not 0 < grid_size < float("inf"):
            raise ValueError("grid_size must be positive, or None for the spacing of the cloud")
        self.extra_dim, self.out_dim, self.grid_size = int(extra_dim), int(out_dim), grid_size
        self.time_enc: nn.Module | None = None
        if time_dim:
            from pinneapple_neural.architectures.crash_solver import FourierTime
            self.time_enc = FourierTime(time_dim)
        features = in_dim + self.extra_dim + 1 + time_dim                    # coordinates, design, thickness, time
        config = {**self.widths["small"], **config}
        norm = config.pop("norm")
        if norm not in ("layer", "batch"):
            raise ValueError("norm must be 'layer' or 'batch'")
        self.backbone = self.make_backbone(in_channels=features, **config)
        if norm == "layer":
            _layer_norm(self.backbone)
        width = config["dec_channels"][0]
        self.head = nn.Sequential(nn.Linear(width + features, width), nn.GELU(), nn.Linear(width, out_dim))

    def _run(self, clouds: list[tuple[torch.Tensor, torch.Tensor]]) -> list[torch.Tensor]:
        """Each cloud is (points (N, 3), features (T, N, F)); returns (T, N, out_dim) for each."""
        feat, coord, cell, sizes, plan = [], [], [], [], []
        for points, features in clouds:
            voxel, inverse = _voxels(points, self.grid_size)
            centre = _voxel_mean(points, inverse, len(voxel))
            for frame in features:
                feat.append(_voxel_mean(frame, inverse, len(voxel)))
                coord.append(centre)
                cell.append(voxel)
                sizes.append(len(voxel))
            plan.append((inverse, len(voxel)))
        counts = torch.tensor(sizes, device=feat[0].device)
        for module in self.backbone.modules():
            if hasattr(module, "shuffle_orders"):
                module.shuffle_orders = self.training
        point = self.backbone({"feat": torch.cat(feat), "coord": torch.cat(coord), "grid_coord": torch.cat(cell),
                               "batch": torch.arange(len(sizes), device=counts.device).repeat_interleave(counts),
                               "offset": counts.cumsum(0)})
        out, start = [], 0
        for (_, features), (inverse, n) in zip(clouds, plan, strict=True):
            t = len(features)
            voxel_out = point.feat[start:start + t * n].reshape(t, n, -1)
            out.append(self.head(torch.cat([voxel_out[:, inverse], features], dim=-1)))
            start += t * n
        return out

    def forward(self, x, *, part=None, part_id=None, thickness=None, extra=None, time=None, mask=None,
                **_) -> torch.Tensor:
        if x.device.type != "cuda":
            raise SpconvUnavailable(f"{self.row} runs on a CUDA device only (spconv has no CPU kernel)")
        if (0 if extra is None else extra.shape[-1]) != self.extra_dim:
            raise ValueError(f"this row was built for {self.extra_dim} extra channel(s)")
        if (time is None) != (self.time_enc is None):
            raise ValueError("a transient row needs time, and a static row must not be given it")
        if mask is None:
            mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        if not mask.any(dim=1).all():
            raise ValueError("every geometry needs at least one valid point")
        if thickness is None:
            thickness = torch.ones(x.shape[:2], dtype=x.dtype, device=x.device)
        parts = [x] + ([] if extra is None else [extra]) + [thickness.unsqueeze(-1)]
        base = torch.cat(parts, dim=-1)
        encoded = None if time is None else self.time_enc(time.to(x.dtype))                       # (B, T, time_dim)
        clouds = []
        for i, valid in enumerate(mask):
            features = base[i][valid].unsqueeze(0)
            if encoded is not None:
                t = encoded.shape[1]
                stamp = encoded[i].unsqueeze(1).expand(-1, features.shape[1], -1)
                features = torch.cat([features.expand(t, -1, -1), stamp], dim=-1)
            clouds.append((x[i][valid][:, :3], features))
        fields = self._run(clouds) if self.training else [f for c in clouds for f in self._run([c])]
        out = fields[0].new_zeros((x.shape[0], fields[0].shape[0], x.shape[1], self.out_dim))
        for i, field in enumerate(fields):
            out[i][:, mask[i]] = field
        return out[:, 0] if time is None else out


def build_ptv3_specs(*, in_dim: int = 3, out_dim: int = 1, extra_dim: int = 0, transient: bool = False,
                     scale: str = "small") -> list[dict]:
    """The ``ptv3`` row in the spec format of ``protocol.run_benchmark``, and ``ptv3_light`` beside it at the small
    scale. Without its dependencies a row is still listed and its ``build`` raises :class:`SpconvUnavailable`, as the
    PhysicsNeMo rows do."""
    if scale not in ("small", "paper"):
        raise ValueError("scale must be 'small' or 'paper'")
    if in_dim != 3:
        return []

    def row(name: str, width: str, notes: str) -> dict:
        return {"name": name, "family": "point", "source": "pointcept",
                "build": lambda: PointTransformerV3Row(in_dim=in_dim, out_dim=out_dim, extra_dim=extra_dim,
                                                       time_dim=8 if transient else 0, **PTV3_WIDTHS[width]),
                "paper": "Wu et al. (2024) — Point Transformer V3, CVPR 2024, arXiv:2312.10035",
                "notes": "built on the authors' MIT code (Pointcept, commit 3229e9b7de); " + notes,
                "uses_parts": False, "uses_extra": extra_dim > 0}

    rows = [row("ptv3", scale, "'small' is adapted to structural fields (four stages, LayerNorm), 'paper' is the "
                              "published model")]
    if scale == "small":
        rows.append(row("ptv3_light", "light", "the small width with narrower channels, about the size of transolver"))
    return rows
