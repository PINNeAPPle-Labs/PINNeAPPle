"""Civilian metallurgical research models (not plant-calibrated)."""

from .continuous_casting import CastingConfig, CastingResult, solve_continuous_casting
from .layerwise_additive import AdditiveConfig, AdditiveResult, solve_layerwise_additive
from .multipass_welding import WeldingConfig, WeldingResult, solve_multipass_welding
from .phase_heat_treatment import (
    BinaryGibbs,
    HeatTreatmentConfig,
    HeatTreatmentResult,
    solve_heat_treatment,
)
from .reduction_shaft import ShaftConfig, ShaftResult, solve_reduction_shaft
from .refractory_life import RefractoryConfig, RefractoryResult, solve_refractory_life

__all__ = [
    "AdditiveConfig",
    "AdditiveResult",
    "solve_layerwise_additive",
    "WeldingConfig",
    "WeldingResult",
    "solve_multipass_welding",
    "RefractoryConfig",
    "RefractoryResult",
    "solve_refractory_life",
    "BinaryGibbs",
    "HeatTreatmentConfig",
    "HeatTreatmentResult",
    "solve_heat_treatment",
    "CastingConfig",
    "CastingResult",
    "solve_continuous_casting",
    "ShaftConfig",
    "ShaftResult",
    "solve_reduction_shaft",
]
