"""Native mesh/time sensitivity of activated multipass thermal and section result."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.metallurgy.deposited_welding import (
    DepositedWeldingConfig,
    solve_deposited_welding,
)

from .deposited_welding import archive_fields, audit_config


def quantities(r):
    d = r.diagnostics()
    return np.array(
        [
            d["peak_temperature_k"],
            d["ever_melted_volume_m3"],
            d["subsolidus_parent_exposure_volume_m3"],
            d["max_above_threshold_s"],
            d["deposited_mass_kg"],
            d["max_abs_final_section_stress_pa"],
            d["max_final_temperature_above_ambient_k"],
            (np.diff(r.thermal_step_time_s) * r.wall_power_w.sum(axis=1)).sum(),
        ]
    )


def experiment(folder, cooling=250.0):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    base = DepositedWeldingConfig(
        cooling_s=cooling,
        thermal_max_step_s=0.02,
        mechanical_active_step_s=0.375,
        mechanical_cool_step_s=3.0,
    )
    rows = []

    def run(name, c):
        r = solve_deposited_welding(c)
        path = folder / f"{name}.npz"
        q, y = archive_fields(r, path)
        audit = audit_config(path, c, q, y)
        v = quantities(r)
        rows.append(
            dict(
                name=name,
                config=asdict(c),
                diagnostics=r.diagnostics(),
                independent_thermal_closure=audit[0],
                independent_section_resultant=audit[1],
                actual_max_thermal_dt_s=float(np.diff(r.thermal_step_time_s).max()),
                quantities=v.tolist(),
            )
        )
        return v

    coarse = run(
        "space_coarse", replace(base, nx=12, ny=8, nz=3, bead_layers=1, track_cells=1, end_cells=2)
    )
    medium = run("space_medium", base)
    fine = run(
        "space_fine", replace(base, nx=28, ny=16, nz=6, bead_layers=3, track_cells=3, end_cells=2)
    )
    t0 = run(
        "time_coarse",
        replace(
            base, thermal_max_step_s=0.08, mechanical_active_step_s=1.5, mechanical_cool_step_s=12.0
        ),
    )
    t1 = run(
        "time_medium",
        replace(
            base, thermal_max_step_s=0.04, mechanical_active_step_s=0.75, mechanical_cool_step_s=6.0
        ),
    )
    report = dict(
        names=[
            "peak_temperature_k",
            "ever_melted_volume_m3",
            "subsolidus_parent_exposure_volume_m3",
            "max_above_threshold_s",
            "deposited_mass_kg",
            "max_abs_final_section_stress_pa",
            "final_temp_offset_k",
            "wall_heat_j",
        ],
        cases=rows,
        spatial_successive_absolute_differences=[
            abs(coarse - medium).tolist(),
            abs(medium - fine).tolist(),
        ],
        temporal_successive_absolute_differences=[abs(t0 - t1).tolist(), abs(t1 - medium).tolist()],
        numerical_only=True,
    )
    (folder / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--cooling", type=float, default=250.0)
    args = parser.parse_args()
    experiment(args.out, args.cooling)
