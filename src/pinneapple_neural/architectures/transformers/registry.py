"""Registry and catalog for transformer time series model family."""
from __future__ import annotations

from dataclasses import dataclass

from .autoformer import Autoformer
from .base import TimeSeriesModelBase
from .fedformer import FEDformer
from .informer import Informer
from .tft import TemporalFusionTransformer
from .timesnet import TimesNet
from .transformer import VanillaTransformer

_REGISTRY: dict[str, type[TimeSeriesModelBase]] = {
    "transformer": VanillaTransformer,
    "vanilla_transformer": VanillaTransformer,

    "informer": Informer,

    "tft": TemporalFusionTransformer,
    "temporal_fusion_transformer": TemporalFusionTransformer,

    "autoformer": Autoformer,
    "fedformer": FEDformer,

    "timesnet": TimesNet,
}

def register_into_global() -> None:
    from pinneapple_neural.architectures._registry_bridge import register_family_registry

    def capabilities(name: str, cls) -> dict:
        # TimeSeriesModelBase family — forecasting transformers over (B, T, D)
        # history (informer.py/tft.py/autoformer.py all take x_past), not
        # per-point coordinate regressors.
        return {"input_kind": "sequence", "expects": ["x_past"], "predicts": ["u"]}

    register_family_registry(_REGISTRY, family="transformers", capabilities_getter=capabilities)

@dataclass
class TransformerCatalog:
    registry: dict[str, type[TimeSeriesModelBase]] | None = None

    def __post_init__(self):
        self.registry = dict(_REGISTRY)

    def list(self):
        return sorted(self.registry.keys())

    def get(self, name: str) -> type[TimeSeriesModelBase]:
        key = name.lower().strip()
        if key not in self.registry:
            raise KeyError(f"Unknown transformer model '{name}'. Available: {self.list()[:20]} ...")
        return self.registry[key]

    def build(self, name: str, **kwargs) -> TimeSeriesModelBase:
        cls = self.get(name)
        return cls(**kwargs)
