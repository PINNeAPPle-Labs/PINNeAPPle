"""Illustrative analytical oilfield production twin, with explicit units and assumptions.

Rates are in stock-tank barrels per day (STB/day); time in years.
Not suitable for reserve estimation, engineering design or field operations.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import exp, isfinite


@dataclass(frozen=True)
class Well:
    name: str
    x_m: float
    y_m: float
    initial_liquid_stb_day: float
    decline_per_year: float = 0.12
    initial_water_cut: float = 0.04
    flood_arrival_year: float = 7.0
    flood_transition_years: float = 1.5
    equipment: str = "beam"
    injection: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("well name must not be empty")
        quantities = (self.x_m, self.y_m, self.initial_liquid_stb_day,
                      self.decline_per_year, self.initial_water_cut,
                      self.flood_arrival_year, self.flood_transition_years)
        if not all(isfinite(v) for v in quantities):
            raise ValueError("well parameters must be finite")
        if self.initial_liquid_stb_day < 0 or self.decline_per_year < 0:
            raise ValueError("rates and decline must be nonnegative")
        if not 0 <= self.initial_water_cut <= 1:
            raise ValueError("water cut must lie in [0,1]")
        if self.flood_transition_years <= 0:
            raise ValueError("flood transition must be positive")


@dataclass(frozen=True)
class WellState:
    name: str
    liquid_stb_day: float
    oil_stb_day: float
    water_stb_day: float
    water_cut: float
    equipment: str


@dataclass(frozen=True)
class FieldState:
    year: float
    wells: tuple[WellState, ...]
    oil_stb_day: float
    water_stb_day: float
    liquid_stb_day: float

    def as_dict(self) -> dict:
        return {
            "year": self.year,
            "oil_stb_day": self.oil_stb_day,
            "water_stb_day": self.water_stb_day,
            "liquid_stb_day": self.liquid_stb_day,
            "wells": [vars(w).copy() for w in self.wells],
            "model_kind": "illustrative_analytical_not_reservoir_simulation",
        }


class OilField:
    """Deterministic analytic decline and water-cut model for a small synthetic field."""

    def __init__(self, wells: Iterable[Well], *, max_water_cut: float = 0.92):
        self.wells = tuple(wells)
        if not self.wells:
            raise ValueError("at least one well is required")
        if len({w.name for w in self.wells}) != len(self.wells):
            raise ValueError("well names must be unique")
        if not isfinite(max_water_cut) or not 0 <= max_water_cut <= 1:
            raise ValueError("max_water_cut must lie in [0,1]")
        if any(w.initial_water_cut > max_water_cut for w in self.wells):
            raise ValueError("max_water_cut must exceed each initial water cut")
        self.max_water_cut = max_water_cut

    def simulate(self, year: float, *, multipliers: dict[str, float] | None = None) -> FieldState:
        """Snapshot. multipliers constrain illustrative equipment/choke throughput."""
        if not isfinite(year) or year < 0:
            raise ValueError("year must be finite and nonnegative")
        multipliers = {} if multipliers is None else dict(multipliers)
        if set(multipliers) - {w.name for w in self.wells}:
            raise ValueError("unknown well in multipliers")
        if any(not isfinite(v) or not 0 <= v <= 1 for v in multipliers.values()):
            raise ValueError("multipliers must lie in [0,1]")
        states = []
        for well in self.wells:
            if well.injection:
                continue
            q = well.initial_liquid_stb_day * exp(-well.decline_per_year * year)
            q *= multipliers.get(well.name, 1.0)
            # Smooth ramp that equals zero at t=0 and tends to one after arrival.
            # Unlike a logistic tail, it cannot make the initial cut negative.
            x = max(0.0, (year - well.flood_arrival_year) / well.flood_transition_years)
            cut = well.initial_water_cut + (
                self.max_water_cut - well.initial_water_cut
            ) * (1.0 - exp(-x)) if x > 0 else well.initial_water_cut
            water = q * cut
            states.append(WellState(well.name, q, q - water, water, cut, well.equipment))
        return FieldState(year, tuple(states),
                          sum(s.oil_stb_day for s in states),
                          sum(s.water_stb_day for s in states),
                          sum(s.liquid_stb_day for s in states))


def demo_field() -> OilField:
    """Six fictitious wells; locations and rates adapted as an illustrative scenario.

    This does not represent an actual field or a calibrated reservoir.
    """
    return OilField((
        Well("P-01", 40, -70, 820, equipment="beam", flood_arrival_year=8),
        Well("P-02", 110, -20, 760, equipment="beam", flood_arrival_year=6),
        Well("P-03", -10, 20, 690, equipment="beam", flood_arrival_year=9),
        Well("P-04", 150, -105, 1450, equipment="esp", flood_arrival_year=5),
        Well("P-05", 30, 100, 1680, equipment="esp", flood_arrival_year=7),
        Well("I-01", 170, 60, 0, equipment="injector", injection=True),
    ))


def run_timeline(field: OilField, *, years: float = 15, steps: int = 180) -> list[FieldState]:
    if not isfinite(years) or years < 0 or steps < 1:
        raise ValueError("years must be finite/nonnegative and steps >= 1")
    return [field.simulate(years * k / steps) for k in range(steps + 1)]
