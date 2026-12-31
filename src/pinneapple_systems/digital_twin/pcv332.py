"""Synthetic gas headspace, linear outlet and PI controller. Teaching only.

Fixed volume and temperature, constant downstream pressure (0 barg).
Inventory above ambient = 30 kg/bar * gauge pressure. Initial outflow
1 kg/s at 12 barg and 52% stroke. Forward Euler, dt=0.1 s.
At 15 s impose an inlet step and freeze the fault branch at specified travel.
No relief system, real valve sizing, plant data or safety predictions.
"""
import json
from collections.abc import Callable


def simulate(stuck_pct: float = 52, step_pct: float = 18) -> dict:
    """Return one sample per second for two independent 120 s runs."""
    for value, limit in [(stuck_pct, 100), (step_pct, 50)]:
        if type(value) not in (float, int) or not 0 <= value <= limit:
            raise ValueError(f"Expected number in [0, {limit}]")

    def run(fault):
        pressure, travel, integral = 12.0, 52.0, 0.0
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
            if tick % 10 == 0:
                rows.append({
                    "t": tick // 10, "bar": pressure, "pct": travel, "cmd": command,
                    "inlet_kg_s": inlet, "outlet_kg_s": outlet,
                })
            if (raw - command) * error <= 0:
                integral += 0.1 * 3 * error
            pressure += 0.1 * (inlet - outlet) / 30
            travel += 0.1 / 1.6 * (command - travel)
        return rows

    return dict(normal=run(False), stuck=run(True), step=step_pct, lock=stuck_pct)


def from_prompt(prompt: str, *, llm: Callable[[str], str]) -> dict:
    """Accept only bounded scenario parameters from an injected text model."""
    spec = json.loads(llm(
        "Return only JSON with stuck_pct (0..100, default 52) and step_pct "
        "(gas inlet increase 0..50, default 18). Scenario: " + prompt
    ))
    if not isinstance(spec, dict) or set(spec) != {"stuck_pct", "step_pct"}:
        raise ValueError("Expected stuck_pct and step_pct only")
    return simulate(**spec)
