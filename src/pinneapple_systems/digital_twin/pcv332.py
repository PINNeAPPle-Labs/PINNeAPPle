"""Synthetic gas headspace, linear outlet and PI controller. Teaching only.

Isothermal gas, 1 bar absolute ambient, 10 m³ horizontal cylinder.
Gas mass = 6 kg/(bar m³) * absolute pressure * gas volume. Initial outflow
1 kg/s at 12 barg and 52% stroke. Forward Euler, dt=0.1 s.
At 15 s impose an inlet step and freeze the fault branch at specified travel.
Water and oil are perfectly segregated with linear drain laws. Optional
liquid inlet pulse from 15 to 60 s. No entrainment, relief system, real valve sizing, plant data or safety predictions.
"""
import json
import math
from collections.abc import Callable


def _level(fraction: float) -> float:
    """Invert circular segment area; return height as fraction of diameter."""
    low, high = -1.0, 1.0
    for _ in range(36):
        z = (low + high) / 2
        area = math.acos(-z) + z * math.sqrt(1 - z * z)
        if area < fraction * math.pi:
            low = z
        else:
            high = z
    return (1 + z) / 2


def simulate(stuck_pct: float = 52, step_pct: float = 18, liquid_pct: float = 0) -> dict:
    """Return one sample per second for two independent 120 s runs."""
    for value, limit in [(stuck_pct, 100), (step_pct, 50), (liquid_pct, 50)]:
        if type(value) not in (float, int) or not 0 <= value <= limit:
            raise ValueError(f"Expected number in [0, {limit}]")

    def run(fault):
        pressure, travel, integral = 12.0, 52.0, 0.0
        water, oil, gas_mass = 2.0, 3.0, 390.0
        rows = []
        for tick in range(1201):
            event = tick >= 150
            if event and fault:
                travel = stuck_pct
            error = pressure - 12
            raw = 52 + 60 * error + integral
            command = min(100, max(0, raw))
            inlet = 1 + (step_pct / 100 if event else 0)
            outlet = travel / 52 * pressure / 12
            pulse = liquid_pct / 100 if 150 <= tick < 600 else 0
            water_in, oil_in = 0.04 * (1 + pulse), 0.03 * (1 + pulse)
            water_out, oil_out = water / 50, oil / 100
            if tick % 10 == 0:
                rows.append({
                    "t": tick // 10, "bar": pressure, "pct": travel, "cmd": command,
                    "water_m3": water, "oil_m3": oil, "gas_kg": gas_mass,
                    "interface": _level(water / 10),
                    "surface": _level((water + oil) / 10),
                    "water_in_m3_s": water_in, "water_out_m3_s": water_out,
                    "oil_in_m3_s": oil_in, "oil_out_m3_s": oil_out,
                    "inlet_kg_s": inlet, "outlet_kg_s": outlet,
                })
            if (raw - command) * error <= 0:
                integral += 0.1 * 3 * error
            water += 0.1 * (water_in - water_out)
            oil += 0.1 * (oil_in - oil_out)
            gas_mass += 0.1 * (inlet - outlet)
            pressure = gas_mass / (6 * (10 - water - oil)) - 1
            travel += 0.1 / 1.6 * (command - travel)
        return rows

    return dict(normal=run(False), stuck=run(True), step=step_pct, lock=stuck_pct, liquid=liquid_pct)


def from_prompt(prompt: str, *, llm: Callable[[str], str]) -> dict:
    """Accept only bounded scenario parameters from an injected text model."""
    spec = json.loads(llm(
        "Return only JSON with stuck_pct (0..100, default 52) and step_pct "
        "(gas inlet increase 0..50, default 18), optional liquid_pct (0..50, default 0). Scenario: " + prompt
    ))
    if not isinstance(spec, dict) or set(spec) - {"liquid_pct"} != {"stuck_pct", "step_pct"}:
        raise ValueError("Expected stuck_pct and step_pct only")
    return simulate(**spec)
