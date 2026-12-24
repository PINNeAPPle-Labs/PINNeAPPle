"""Actual moving thermal FV and axisymmetric Q4 space/time study."""

import json
import sys
from dataclasses import asdict, fields, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pinneapple_simulation.oilfield.axisymmetric_integrity import (
    AxisymmetricIntegrityConfig,
    solve_axisymmetric_integrity,
)


def run(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    base = AxisymmetricIntegrityConfig(cycles=1, cycle_s=180.0, step_s=3.0)
    configs = [
        ("space_12x4", replace(base, axial_cells=12, radial_cells=4)),
        ("space_24x8", base),
        ("space_48x16", replace(base, axial_cells=48, radial_cells=16)),
        ("time_6", replace(base, axial_cells=12, radial_cells=4, step_s=6.0)),
        ("time_3", replace(base, axial_cells=12, radial_cells=4, step_s=3.0)),
        ("time_1p5", replace(base, axial_cells=12, radial_cells=4, step_s=1.5)),
    ]
    rows = []
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for label, c in configs:
        r = solve_axisymmetric_integrity(c)
        d = r.diagnostics()
        row = {
            "label": label,
            "config": asdict(c),
            **d,
            "mean_final_temperature_k": float(r.wall_temperature_k[-1].mean()),
            "mid_final_hoop_pa": float(
                np.mean(r.stress_pa[-1, c.axial_cells // 2 - 1 : c.axial_cells // 2 + 1, 0, 2])
            ),
            "ambient_heat_j": float(np.sum(np.diff(r.time_s)[:, None] * r.step_outer_heat_w)),
        }
        rows.append(row)
        np.savez_compressed(
            folder / (label + ".npz"),
            **{f.name: getattr(r, f.name) for f in fields(r) if f.name != "config"},
        )
        print(label, row, flush=True)
        if label.startswith("space"):
            z = (np.arange(c.axial_cells) + 0.5) * c.dx_m
            ax[0, 0].plot(z, r.wall_temperature_k[-1, :, 0], label=label)
            ax[0, 1].plot(z, 1e-6 * r.stress_pa[-1, :, 0, 2], label=label)
            ax[1, 0].plot(z, 1e6 * (r.inner_radius_m[-1] - r.inner_radius_m[0]), label=label)
            ax[1, 1].plot(z, 1e-6 * r.von_mises_pa[-1].max(axis=1), label=label)
    for a, title, unit in zip(
        ax.flat,
        (
            "Inner wall cell temperature",
            "Inner element hoop stress",
            "Wall loss",
            "Maximum radial-section von Mises",
        ),
        ("K", "MPa", "µm", "MPa"),
        strict=True,
    ):
        a.set(title=title, xlabel="Axial coordinate (m)", ylabel=unit)
        a.legend()
        a.grid(alpha=0.2)
    fig.suptitle("Native axisymmetric integrity mesh sensitivity, t=180 s")
    fig.savefig(folder / "convergence.png", dpi=160)
    plt.close(fig)
    metrics = {
        "mean_final_temperature_k": 0.3,
        "mid_final_hoop_pa": 0.5e6,
        "max_von_mises_pa": 1e6,
        "max_loss_m": 2e-6,
        "max_displacement_m": 5e-6,
        "ambient_heat_j": 100.0,
    }
    comparisons = {}
    for name, rr in (("space", rows[:3]), ("time", rows[3:])):
        comparisons[name] = {}
        for k, tol in metrics.items():
            v = [x[k] for x in rr]
            a, b = abs(v[1] - v[0]), abs(v[2] - v[1])
            comparisons[name][k] = {
                "values": v,
                "coarse_to_mid": a,
                "mid_to_fine": b,
                "tolerance": tol,
                "pass": bool(b <= tol and b <= a + 1e-12),
            }
    (folder / "study.json").write_text(
        json.dumps({"cases": rows, "comparisons": comparisons}, indent=2) + "\n"
    )
    return comparisons


if __name__ == "__main__":
    run(sys.argv[1])
