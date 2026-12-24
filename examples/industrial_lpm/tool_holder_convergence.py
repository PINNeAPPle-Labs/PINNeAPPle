"""Independent numerical space/time study for actual 3-D insert plus holder."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.metallurgy.tool_holder_3d import ToolHolderConfig, solve_tool_holder

from .tool_holder_3d import archive_fields, audit_config


def quantities(r):
    d = r.diagnostics()
    return np.array(
        [
            d["peak_surface_temperature_k"],
            d["peak_insert_temperature_k"],
            d["peak_holder_temperature_k"],
            d["final_max_wear_depth_m"],
            d["final_patch_mean_wear_m"],
            d["tool_heat_input_j"],
            d["net_seating_contact_energy_j"],
            sum(d["heat_removed_j"].values()),
        ]
    )


def experiment(folder, cycles=6):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    base = ToolHolderConfig(cycles=cycles)
    rows = []

    def run(name, c):
        r = solve_tool_holder(c)
        path = folder / f"{name}.npz"
        q, y = archive_fields(r, path)
        audit = audit_config(path, c, q, y)
        v = quantities(r)
        rows.append(
            dict(
                name=name,
                config=asdict(c),
                diagnostics=r.diagnostics(),
                independent_cell_balance=audit,
                actual_max_step_s=float(np.diff(r.time_s).max()),
                quantities=v.tolist(),
            )
        )
        return v

    coarse = run(
        "space_coarse",
        replace(
            base,
            cells=5,
            width_cells=4,
            height_cells=4,
            patch_width_cells=1,
            patch_height_cells=1,
            holder_cells=5,
            holder_side_cells=1,
        ),
    )
    medium = run("space_medium", base)
    fine = run(
        "space_fine",
        replace(
            base,
            cells=14,
            width_cells=10,
            height_cells=8,
            patch_width_cells=4,
            patch_height_cells=4,
            holder_cells=14,
            holder_side_cells=2,
        ),
    )
    t0 = run("time_coarse", replace(base, step_s=0.5))
    t1 = run("time_fine", replace(base, step_s=0.125))
    report = dict(
        names=[
            "peak_surface_temperature_k",
            "peak_insert_temperature_k",
            "peak_holder_temperature_k",
            "max_local_wear_m",
            "patch_mean_wear_m",
            "tool_heat_j",
            "seating_heat_j",
            "ambient_loss_j",
        ],
        cases=rows,
        spatial_successive_absolute_differences=[
            abs(coarse - medium).tolist(),
            abs(medium - fine).tolist(),
        ],
        temporal_successive_absolute_differences=[
            abs(t0 - medium).tolist(),
            abs(medium - t1).tolist(),
        ],
        numerical_only=True,
    )
    (folder / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--cycles", type=int, default=6)
    args = p.parse_args()
    experiment(args.out, args.cycles)
