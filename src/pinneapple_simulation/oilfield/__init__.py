"""Illustrative oil-field monitoring and optional native reservoir simulation.

The independent monitoring model is inspired by MatinShahin/digital-oil-field (MIT).
The monitoring model itself is not a multiphase simulator. Explicit OPM Flow
bridges run an installed external reservoir solver with separate contracts.
"""

from .axisymmetric_integrity import (
    AxisymmetricIntegrityConfig,
    AxisymmetricIntegrityResult,
    audit_axisymmetric,
    solve_axisymmetric_integrity,
)
from .biot_consolidation import (
    BiotConfig,
    BiotResult,
    BiotSchedule,
    solve_biot,
    terzaghi_excess_pressure,
)
from .compositional_displacement import (
    CompositionalConfig,
    CompositionalResult,
    binary_flash,
    solve_compositional,
)
from .health import HealthAssessment, assess_esp, compare_intervention, mitigate_esp
from .history_match import (
    HistoryMatchConfig,
    HistoryMatchResult,
    HistoryObservations,
    evaluate_history,
    fit_history,
    simulate_history,
    split_observations,
    synthetic_observations,
)
from .layered_history_match import (
    LayeredHistoryConfig,
    LayeredHistoryResult,
    evaluate_layered,
    fit_layered,
    simulate_layered,
)
from .model import FieldState, OilField, Well, WellState, demo_field, run_timeline
from .opm import OpmWaterflood, OpmWaterfloodResult, run_opm_waterflood, waterflood_deck
from .opm_cases import (
    OpmCartesianGrid,
    OpmControl,
    OpmDeadOilFluid,
    OpmImmiscibleGasFluid,
    OpmNativeRun,
    OpmNumerics,
    OpmReservoirCase,
    OpmReservoirFields,
    OpmScheduleInterval,
    OpmSummary,
    OpmSummaryColumn,
    OpmWell,
    read_opm_summary,
    reservoir_deck,
    run_opm_deck,
    run_opm_reservoir,
)
from .pipe_integrity import PipeIntegrityConfig, PipeIntegrityResult, solve_pipe_integrity
from .thermal_flowline import (
    ThermalFlowlineConfig,
    ThermalFlowlineResult,
    audit_thermal_flowline,
    solve_thermal_flowline,
)
from .transient_flow_assurance import FlowAssuranceConfig, FlowAssuranceResult, solve_flow_assurance

__all__ = [
    "AxisymmetricIntegrityConfig",
    "AxisymmetricIntegrityResult",
    "solve_axisymmetric_integrity",
    "audit_axisymmetric",
    "ThermalFlowlineConfig",
    "ThermalFlowlineResult",
    "solve_thermal_flowline",
    "audit_thermal_flowline",
    "LayeredHistoryConfig",
    "LayeredHistoryResult",
    "simulate_layered",
    "fit_layered",
    "evaluate_layered",
    "PipeIntegrityConfig",
    "PipeIntegrityResult",
    "solve_pipe_integrity",
    "BiotConfig",
    "BiotResult",
    "BiotSchedule",
    "solve_biot",
    "terzaghi_excess_pressure",
    "FlowAssuranceConfig",
    "FlowAssuranceResult",
    "solve_flow_assurance",
    "CompositionalConfig",
    "CompositionalResult",
    "binary_flash",
    "solve_compositional",
    "HistoryMatchConfig",
    "HistoryMatchResult",
    "HistoryObservations",
    "simulate_history",
    "fit_history",
    "evaluate_history",
    "synthetic_observations",
    "split_observations",
    "OilField",
    "Well",
    "FieldState",
    "WellState",
    "demo_field",
    "run_timeline",
    "HealthAssessment",
    "assess_esp",
    "mitigate_esp",
    "compare_intervention",
    "OpmWaterflood",
    "OpmWaterfloodResult",
    "run_opm_waterflood",
    "waterflood_deck",
    "OpmCartesianGrid",
    "OpmControl",
    "OpmDeadOilFluid",
    "OpmImmiscibleGasFluid",
    "OpmNativeRun",
    "OpmNumerics",
    "OpmReservoirCase",
    "OpmReservoirFields",
    "OpmScheduleInterval",
    "OpmSummary",
    "OpmSummaryColumn",
    "OpmWell",
    "read_opm_summary",
    "reservoir_deck",
    "run_opm_deck",
    "run_opm_reservoir",
]
