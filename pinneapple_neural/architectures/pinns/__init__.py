from __future__ import annotations

"""PINN model family — all variants, base classes, and registry."""

from .base import PINNBase, PINNOutput
from .bpinn import (
    BayesianLinear,
    BayesianPINN,
    BPINNConfig,
)
from .inverse import InversePINN
from .physics_diffusion import (
    ComposedGuidance,
    DataConsistencyGuidance,
    DSMLoss,
    EDMNoiseScheduler,
    MLPDenoiser,
    PDEResidualGuidance,
    PhysicsInformedDiffusion,
    PIDiffConfig,
    VPNoiseScheduler,
)
from .pielm import PIELM
from .pinn_lstm import PINNLSTM
from .pinnsformer import PINNsFormer
from .pinnsformer_paper import PINNsFormerPaper, WaveAct
from .registry import PINNCatalog
from .vanilla import VanillaPINN
from .vpinn import VPINN
from .xpinn import XPINN, SubnetWrapper
from .xtfc import XTFC, XTFCConfig, build_xtfc, tfc_available

__all__ = [
    # base
    "PINNBase",
    "PINNOutput",
    # model variants
    "VanillaPINN",
    "InversePINN",
    "PIELM",
    "PINNLSTM",
    "PINNsFormer",
    "PINNsFormerPaper",
    "WaveAct",
    "VPINN",
    "XPINN",
    "SubnetWrapper",
    "XTFC",
    "XTFCConfig",
    "build_xtfc",
    "tfc_available",
    # Bayesian PINN
    "BayesianPINN",
    "BPINNConfig",
    "BayesianLinear",
    # Physics-Informed Diffusion
    "PhysicsInformedDiffusion",
    "PIDiffConfig",
    "MLPDenoiser",
    "VPNoiseScheduler",
    "EDMNoiseScheduler",
    "DSMLoss",
    "PDEResidualGuidance",
    "DataConsistencyGuidance",
    "ComposedGuidance",
    # registry
    "PINNCatalog",
]
