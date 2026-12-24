"""Civilian metallurgical research models (not plant-calibrated)."""

from .continuous_casting import CastingConfig, CastingResult, solve_continuous_casting
from .phase_heat_treatment import (
    BinaryGibbs,
    HeatTreatmentConfig,
    HeatTreatmentResult,
    solve_heat_treatment,
)
from .reduction_shaft import ShaftConfig, ShaftResult, solve_reduction_shaft

__all__ = [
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
