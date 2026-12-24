"""PINNeAPPle-owned illustrative digital oil-field simulation and condition monitoring.

Inspired by the capabilities of MatinShahin/digital-oil-field (MIT).
This is an independent, auditable Python implementation; it is *not* a
reservoir-flow, multiphase or ESP reliability simulator.
"""
from .health import HealthAssessment, assess_esp, compare_intervention, mitigate_esp
from .model import FieldState, OilField, Well, WellState, demo_field, run_timeline
from .opm import OpmWaterflood, OpmWaterfloodResult, run_opm_waterflood, waterflood_deck

__all__ = ["OilField", "Well", "FieldState", "WellState", "demo_field", "run_timeline",
           "HealthAssessment", "assess_esp", "mitigate_esp", "compare_intervention"]

from .opm import OpmWaterflood, OpmWaterfloodResult, run_opm_waterflood, waterflood_deck

__all__ += ["OpmWaterflood", "OpmWaterfloodResult", "run_opm_waterflood", "waterflood_deck"]
