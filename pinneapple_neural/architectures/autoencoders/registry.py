"""Registry and catalog for autoencoder model family."""
from __future__ import annotations

from dataclasses import dataclass

from .ae_2d import Autoencoder2D
from .ae_rom_hybrid import AEROMHybrid
from .base import AEBase
from .conservation_latent import ConservationConstrainedAutoencoder
from .dense_ae import DenseAutoencoder
from .kae import KAEAutoencoder
from .koopman_pi_ae import PhysicsInformedKoopmanAutoencoder
from .vae import VariationalAutoencoder

_REGISTRY: dict[str, type[AEBase]] = {
    "dense_ae": DenseAutoencoder,
    "dense": DenseAutoencoder,
    "ae": DenseAutoencoder,

    "autoencoder_2d": Autoencoder2D,
    "ae_2d": Autoencoder2D,

    "vae": VariationalAutoencoder,
    "variational_autoencoder": VariationalAutoencoder,

    "kae": KAEAutoencoder,
    "kernel_ae": KAEAutoencoder,

    "pi_koopman_ae": PhysicsInformedKoopmanAutoencoder,
    "koopman_pi_ae": PhysicsInformedKoopmanAutoencoder,

    "ae_rom_hybrid": AEROMHybrid,
    "rom_hybrid": AEROMHybrid,

    "conservation_ae": ConservationConstrainedAutoencoder,
    "conservation_rom": ConservationConstrainedAutoencoder,
    "latent_conservation": ConservationConstrainedAutoencoder,
}

def register_into_global() -> None:
    from pinneapple_neural.architectures._registry_bridge import register_family_registry

    def capabilities(name: str, cls) -> dict:
        # Reconstruct x -> x_hat (encode/decode a field), not coords -> solution.
        return {"input_kind": "autoencoder", "expects": ["x"], "predicts": ["u"]}

    register_family_registry(_REGISTRY, family="autoencoders", capabilities_getter=capabilities)

@dataclass
class AutoencoderCatalog:
    """
    Group entrypoint:
      cat = AutoencoderCatalog()
      model = cat.build("vae", input_dim=..., latent_dim=...)
    """
    registry: dict[str, type[AEBase]] = None

    def __post_init__(self):
        self.registry = dict(_REGISTRY)

    def list(self):
        return sorted(self.registry.keys())

    def get(self, name: str) -> type[AEBase]:
        key = name.lower().strip()
        if key not in self.registry:
            raise KeyError(f"Unknown autoencoder '{name}'. Available: {self.list()[:20]} ...")
        return self.registry[key]

    def build(self, name: str, **kwargs) -> AEBase:
        cls = self.get(name)
        return cls(**kwargs)
