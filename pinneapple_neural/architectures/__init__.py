from .adapters.base import select_adapter
from .afno import AFNO, AFNOLayer
from .base import BaseModel, ModelOutput
from .catalog import ModelCatalog

# MeshGraphNet — canonical implementation lives in graphnn
from .graphnn.mesh_graph_net import MeshGraphNet
from .group_b_registry import GroupBCatalog
from .hash_grid import HashGridEncoding, HashGridMLP
from .instantiate import InstantiateReport

# Physics-informed training in latent space (issue #472)
from .latent_physics.latent_pinn import LatentPINN
from .latent_physics.physics_mgn import PhysicsInformedMeshGraphNet

# Latent-predictive (JEPA-style) representation learning for time series
from .latent_predictive import (
    LatentPredictiveConfig,
    LatentPredictiveModel,
    LatentPredictiveOutput,
    TemporalEncoder,
)
from .modified_mlp import FourierFeatureEmbedding, ModifiedMLP

# Populate ModelRegistry with all families on import
from .register_all import register_all as _register_all
from .registry import ModelRegistry, ModelSpec

# Group B architectures (standalone building blocks)
from .siren import SIREN, SineLayer

_register_all()

__all__ = [
    # Base
    "BaseModel",
    "ModelOutput",
    # Registry
    "ModelRegistry",
    "ModelSpec",
    "InstantiateReport",
    "ModelCatalog",
    "select_adapter",
    # Group B architectures
    "SIREN",
    "SineLayer",
    "ModifiedMLP",
    "FourierFeatureEmbedding",
    "HashGridMLP",
    "HashGridEncoding",
    "MeshGraphNet",
    "AFNO",
    "AFNOLayer",
    "GroupBCatalog",
    # Physics-informed training in latent space
    "LatentPredictiveConfig",
    "LatentPredictiveModel",
    "LatentPredictiveOutput",
    "TemporalEncoder",
    "LatentPINN",
    "PhysicsInformedMeshGraphNet",
]
