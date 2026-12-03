from __future__ import annotations
"""U-Net for regular grids: the baseline every field-prediction benchmark is expected to have.

Why this is here and not in a domain package
--------------------------------------------
Two U-Nets existed in the repository and neither could be used as a model: ``SphereUNet`` pads periodically for a
geographic sphere and ``DuarteUNet`` is the specific architecture of one paper's black-hole forecast. Both are
correct for their domain and useless for "compare a U-Net against an FNO and a DeepONet on this field", which is the
comparison a surrogate campaign runs first. This is the plain multi-scale U-Net, registered like the convolutions, so
it is buildable by name and appears in the same registry and the same benchmark as everything else.

What it guarantees, because a physics field punishes the alternative
--------------------------------------------------------------------
* the output is the same ``(H, W)`` as the input, for **any** size -- odd sizes included. The upsampling crops the
  skip connection to the decoder's shape instead of asking for a power of two, so a 63x97 grid works and the boundary
  is not a half-cell off (the error this would otherwise produce looks exactly like a physics error);
* the skip connections are concatenations, not additions, so the high-frequency detail the encoder dropped is carried
  back rather than re-invented -- the reason a U-Net is a fair baseline for a field with sharp gradients;
* no sampling, no padding trick: the same input gives the same output, which is what makes it a deterministic
  baseline instead of one more thing to debug.
"""

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import ConvModelBase, ConvOutput


class _DoubleConv(nn.Module):
    """Two 3x3 convolutions with normalization and GELU -- the U-Net's repeated unit."""

    def __init__(self, in_channels: int, out_channels: int, *, norm: str = "group", groups: int = 8,
                 dropout: float = 0.0) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            _norm(norm, out_channels, groups),
            nn.GELU(),
            nn.Dropout2d(float(dropout)) if float(dropout) > 0 else nn.Identity(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            _norm(norm, out_channels, groups),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


def _norm(kind: str, channels: int, groups: int) -> nn.Module:
    """``group`` is the default because a physics batch is small and BatchNorm then reports the batch's statistics."""
    kind = str(kind).lower()
    if kind == "none":
        return nn.Identity()
    if kind == "batch":
        return nn.BatchNorm2d(channels)
    if kind == "instance":
        return nn.InstanceNorm2d(channels, affine=True)
    if kind == "group":
        g = max(1, min(int(groups), channels))
        while channels % g != 0 and g > 1:
            g -= 1
        return nn.GroupNorm(num_groups=g, num_channels=channels)
    raise ValueError(f"Unknown norm='{kind}'. Use one of: none|batch|group|instance.")


class UNet2d(ConvModelBase):
    """A U-Net over a 2-D field. Input ``(B, in_channels, H, W)``, output the same shape.

    ``depth`` is the number of downsamplings; the receptive field grows by roughly ``2**depth``, which is the knob to
    turn when the field has structure at the scale of the whole domain (a recirculation, a thermal plume).
    """

    def __init__(self, in_channels: int = 1, out_channels: int = 1, base_channels: int = 16, depth: int = 3,
                 norm: str = "group", norm_groups: int = 8, dropout: float = 0.0) -> None:
        super().__init__()
        depth = int(depth)
        if depth < 1:
            raise ValueError("depth must be at least 1: a U-Net with no downsampling is a stack of convolutions")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.base_channels = int(base_channels)
        self.depth = depth
        channels = [int(base_channels) * (2 ** level) for level in range(depth + 1)]

        self.down = nn.ModuleList()
        previous = self.in_channels
        for width in channels:
            self.down.append(_DoubleConv(previous, width, norm=norm, groups=norm_groups, dropout=dropout))
            previous = width
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.up = nn.ModuleList()
        self.fuse = nn.ModuleList()
        for level in range(depth - 1, -1, -1):
            self.fuse.append(_DoubleConv(channels[level + 1] + channels[level], channels[level], norm=norm,
                                         groups=norm_groups, dropout=dropout))
        self.head = nn.Conv2d(channels[0], self.out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> ConvOutput:                        # type: ignore[override]
        if x.dim() != 4:
            raise ValueError(f"UNet2d expects (B, C, H, W), got {tuple(x.shape)}")
        skips: list[torch.Tensor] = []
        h = x
        for level, block in enumerate(self.down):
            h = block(h)
            if level < self.depth:
                skips.append(h)
                h = self.pool(h)
        for block, skip in zip(self.fuse, reversed(skips), strict=True):
            # bilinear upsampling then crop: the decoder's shape is the skip's shape, whatever halving did to an odd
            # dimension. This is what makes an arbitrary grid work instead of only a power of two.
            h = F.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            h = block(torch.cat([h, skip], dim=1))
        y = self.head(h)
        extras: dict[str, Any] = {"receptive_field_px": 2 ** (self.depth + 1) - 1}
        return ConvOutput(y=y, losses={}, extras=extras)
