"""Transparent rule-based ESP health scenarios; no trained AI or real failure calibration."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from .model import FieldState, OilField


@dataclass(frozen=True)
class HealthAssessment:
    well_name: str
    vibration_mm_s: float
    threshold_mm_s: float
    status: str
    model_kind: str = "illustrative_threshold_not_predictive_AI"


def assess_esp(well_name: str, vibration_mm_s: float, *, threshold_mm_s: float = 7.1) -> HealthAssessment:
    if not well_name or not all(isfinite(v) for v in (vibration_mm_s, threshold_mm_s)):
        raise ValueError("well and vibration parameters must be valid and finite")
    if vibration_mm_s < 0 or threshold_mm_s <= 0:
        raise ValueError("vibration must be nonnegative and threshold positive")
    return HealthAssessment(well_name, vibration_mm_s, threshold_mm_s,
                            "alert" if vibration_mm_s >= threshold_mm_s else "normal")


def mitigate_esp(field: OilField, year: float, well_name: str, *,
                 speed_fraction: float = 0.85) -> FieldState:
    """Hypothetical derating; speed and throughput assumed proportional (not an ESP curve)."""
    if not isfinite(speed_fraction) or not 0 <= speed_fraction <= 1:
        raise ValueError("speed_fraction must lie in [0,1]")
    matches = [w for w in field.wells if w.name == well_name]
    if len(matches) != 1 or matches[0].equipment != "esp" or matches[0].injection:
        raise ValueError("target must be an ESP production well")
    return field.simulate(year, multipliers={well_name: speed_fraction})


def compare_intervention(field: OilField, year: float, well_name: str, *,
                         speed_fraction: float = 0.85) -> dict:
    """Compare instantaneous oil rate only. No avoided downtime or economic claim."""
    baseline = field.simulate(year)
    derated = mitigate_esp(field, year, well_name, speed_fraction=speed_fraction)
    return {
        "baseline_oil_stb_day": baseline.oil_stb_day,
        "derated_oil_stb_day": derated.oil_stb_day,
        "oil_rate_difference_stb_day": derated.oil_stb_day - baseline.oil_stb_day,
        "note": "Instantaneous hypothetical comparison; no failure-time forecast.",
    }
