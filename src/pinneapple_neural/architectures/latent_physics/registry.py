"""Registry and catalog for the latent-space physics models (issue #472)."""
from __future__ import annotations

from dataclasses import dataclass

import torch.nn as nn

from .latent_pinn import LatentPINN
from .physics_mgn import PhysicsInformedMeshGraphNet

_REGISTRY: dict[str, type[nn.Module]] = {
    "latent_pinn": LatentPINN,
    "latentpinn": LatentPINN,
    "physics_mgn": PhysicsInformedMeshGraphNet,
    "physics_informed_mesh_graph_net": PhysicsInformedMeshGraphNet,
}


def register_into_global() -> None:
    from pinneapple_neural.architectures._registry_bridge import register_family_registry

    def capabilities(name: str, cls) -> dict:
        if cls is LatentPINN:
            # (x, t, z) -> u at scattered collocation points; the residual is autograd through the trunk.
            return {"input_kind": "pointwise_coords", "expects": ["x", "z"], "predicts": ["u"],
                    "supports_physics_loss": True}
        # A graph in, a per-node field out; the physics term is the residual of the decoded field on the mesh.
        return {"input_kind": "graph", "expects": ["graph"], "predicts": ["u"],
                "supports_physics_loss": True}

    register_family_registry(_REGISTRY, family="latent_physics", capabilities_getter=capabilities)


@dataclass
class LatentPhysicsCatalog:
    """Group entrypoint: ``cat = LatentPhysicsCatalog(); cat.list()``."""
    registry: dict[str, type[nn.Module]] = None

    def __post_init__(self) -> None:
        self.registry = dict(_REGISTRY)

    def list(self) -> list[str]:
        return sorted(self.registry.keys())

    def get(self, name: str) -> type[nn.Module]:
        key = name.lower().strip()
        if key not in self.registry:
            raise KeyError(f"Unknown latent-physics model '{name}'. Available: {self.list()}")
        return self.registry[key]

    def build(self, name: str, **kwargs) -> nn.Module:
        return self.get(name)(**kwargs)


__all__ = ["LatentPhysicsCatalog"]
