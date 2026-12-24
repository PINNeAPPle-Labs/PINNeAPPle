"""Civilian metallurgical research models (not plant-calibrated)."""

from .axisymmetric_shaft import (
    AxisymmetricShaftConfig,
    AxisymmetricShaftResult,
    solve_axisymmetric_shaft,
)
from .continuous_casting import CastingConfig, CastingResult, solve_continuous_casting
from .deposited_welding import (
    DepositedWeldingConfig,
    DepositedWeldingResult,
    solve_deposited_welding,
)
from .graded_casting import GradedCastingConfig, GradedCastingResult, solve_graded_casting
from .layerwise_additive import AdditiveConfig, AdditiveResult, solve_layerwise_additive
from .machining_wear import (
    MachiningWearConfig,
    MachiningWearResult,
    causal_prefix,
    solve_machining_wear,
    synthetic_observations,
)
from .multipass_welding import WeldingConfig, WeldingResult, solve_multipass_welding
from .phase_heat_treatment import (
    BinaryGibbs,
    HeatTreatmentConfig,
    HeatTreatmentResult,
    solve_heat_treatment,
)
from .phase_plate import PhasePlateConfig, PhasePlateResult, PhaseTable, solve_phase_plate
from .reduction_shaft import ShaftConfig, ShaftResult, solve_reduction_shaft
from .refractory_life import RefractoryConfig, RefractoryResult, solve_refractory_life
from .refractory_rz import RefractoryRZConfig, RefractoryRZResult, solve_refractory_rz
from .tdb_equilibrium import BinaryTdbResult, binary_tdb_equilibrium
from .tool_holder_3d import ToolHolderConfig, ToolHolderResult, solve_tool_holder, tool_observations

__all__ = [
    "ToolHolderConfig",
    "ToolHolderResult",
    "solve_tool_holder",
    "tool_observations",
    "DepositedWeldingConfig",
    "DepositedWeldingResult",
    "solve_deposited_welding",
    "RefractoryRZConfig",
    "RefractoryRZResult",
    "solve_refractory_rz",
    "PhasePlateConfig",
    "PhasePlateResult",
    "PhaseTable",
    "solve_phase_plate",
    "BinaryTdbResult",
    "binary_tdb_equilibrium",
    "GradedCastingConfig",
    "GradedCastingResult",
    "solve_graded_casting",
    "AxisymmetricShaftConfig",
    "AxisymmetricShaftResult",
    "solve_axisymmetric_shaft",
    "MachiningWearConfig",
    "MachiningWearResult",
    "solve_machining_wear",
    "synthetic_observations",
    "causal_prefix",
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
