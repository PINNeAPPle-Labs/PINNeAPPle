from __future__ import annotations
"""Registry and catalog for convolution model family."""

from dataclasses import dataclass

from .base import ConvModelBase
from .conv1d import Conv1DModel
from .conv2d import Conv2DModel
from .conv3d import Conv3DModel
from .unet import UNet2d


_REGISTRY: dict[str, type[ConvModelBase]] = {
    "conv1d": Conv1DModel,
    "conv_1d": Conv1DModel,

    "conv2d": Conv2DModel,
    "conv_2d": Conv2DModel,

    "conv3d": Conv3DModel,
    "conv_3d": Conv3DModel,

    # the plain multi-scale U-Net: the baseline a field-prediction comparison is expected to have, and the one the
    # repository did not have anywhere instantiable by name
    "unet": UNet2d,
    "u_net": UNet2d,
    "unet2d": UNet2d,
}

_GRID_RANK = {
    Conv1DModel: "grid_1d",
    Conv2DModel: "grid_2d",
    Conv3DModel: "grid_3d",
    UNet2d: "grid_2d",
}


def register_into_global() -> None:
    from pinneapple_neural.architectures._registry_bridge import register_family_registry

    def capabilities(name: str, cls) -> dict:
        # All expect a channel-first rasterized grid tensor, not scattered
        # (N, in_dim) points.
        return {"input_kind": _GRID_RANK.get(cls, "grid"), "expects": ["u_grid"], "predicts": ["u"]}

    register_family_registry(_REGISTRY, family="convolutions", capabilities_getter=capabilities)

@dataclass
class ConvolutionCatalog:
    registry: dict[str, type[ConvModelBase]] = None

    def __post_init__(self):
        self.registry = dict(_REGISTRY)

    def list(self):
        return sorted(self.registry.keys())

    def get(self, name: str) -> type[ConvModelBase]:
        key = name.lower().strip()
        if key not in self.registry:
            raise KeyError(f"Unknown convolution model '{name}'. Available: {self.list()[:20]} ...")
        return self.registry[key]

    def build(self, name: str, **kwargs) -> ConvModelBase:
        cls = self.get(name)
        return cls(**kwargs)
