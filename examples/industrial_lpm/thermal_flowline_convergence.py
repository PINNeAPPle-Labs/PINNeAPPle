"""Run explicit mesh/time sensitivity with archived native fields."""

import json
import sys
from dataclasses import asdict, fields, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pinneapple_simulation.oilfield.thermal_flowline import (
    ThermalFlowlineConfig,
    solve_thermal_flowline,
)


def run(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    base = ThermalFlowlineConfig(duration_s=24.0, snapshots=13)
    cases = [
        ("space48", replace(base, cells=48, max_step_s=0.02)),
        ("space96", replace(base, cells=96, max_step_s=0.02)),
        ("space192", replace(base, cells=192, max_step_s=0.02)),
        ("time_coarse", replace(base, cells=48, max_step_s=0.015)),
        ("time_mid", replace(base, cells=48, max_step_s=0.0075)),
        ("time_fine", replace(base, cells=48, max_step_s=0.00375)),
    ]
    rows = []
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for label, c in cases:
        r = solve_thermal_flowline(c)
        d = r.diagnostics()
        q = 0.5 * (r.face_station_m[:-1] + r.face_station_m[1:])
        row = {
            "label": label,
            "config": asdict(c),
            **d,
            "outlet_pressure_pa": float(r.pressure_pa[-1, -1]),
            "outlet_temperature_k": float(r.temperature_k[-1, -1]),
            "mean_temperature_k": float(np.average(r.temperature_k[-1], weights=r.volume_m3)),
            "outlet_gas_fraction": float(r.gas_fraction[-1, -1]),
        }
        rows.append(row)
        np.savez_compressed(
            folder / (label + ".npz"),
            **{f.name: getattr(r, f.name) for f in fields(r) if f.name != "config"},
        )
        if label.startswith("space"):
            ax[0, 0].plot(q, r.pressure_pa[-1] / 1e6, label=label)
            ax[0, 1].plot(q, r.temperature_k[-1], label=label)
            ax[1, 0].plot(q, r.gas_fraction[-1], label=label)
            ax[1, 1].plot(q, r.wall_temperature_k[-1], label=label)
        print(label, row, flush=True)
    for a, t, y in zip(
        ax.flat,
        ["Fluid pressure", "Fluid temperature", "Gas volume fraction", "Wall temperature"],
        ["MPa", "K", "fraction", "K"],
        strict=True,
    ):
        a.set(title=t, xlabel="Arc-length station (m)", ylabel=y)
        a.grid(alpha=0.2)
        a.legend()
    fig.suptitle("Native thermal flowline spatial sensitivity, t=24 s")
    fig.savefig(folder / "convergence.png", dpi=155)
    plt.close(fig)
    metrics = {
        "outlet_pressure_pa": 5000.0,
        "outlet_temperature_k": 0.2,
        "mean_temperature_k": 0.1,
        "outlet_gas_fraction": 0.005,
        "wall_heat_j": 1e5,
        "ambient_heat_loss_j": 5e4,
    }
    comparisons = {}
    for name, rr in (("space", rows[:3]), ("time", rows[3:])):
        comparisons[name] = {}
        for k, tol in metrics.items():
            vals = [x[k] for x in rr]
            a, b = abs(vals[1] - vals[0]), abs(vals[2] - vals[1])
            comparisons[name][k] = {
                "values": vals,
                "coarse_to_mid": a,
                "mid_to_fine": b,
                "tolerance": tol,
                "pass": bool(b <= tol and b <= a + 1e-10),
            }
    (folder / "study.json").write_text(
        json.dumps({"cases": rows, "comparisons": comparisons}, indent=2) + "\n"
    )
    return comparisons


if __name__ == "__main__":
    run(sys.argv[1])
