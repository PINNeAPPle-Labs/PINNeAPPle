"""Reproducible numerical-resolution experiment; not plant calibration."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.metallurgy.axisymmetric_shaft import (
    AxisymmetricShaftConfig,
    solve_axisymmetric_shaft,
)
from pinneapple_simulation.metallurgy.reduction_shaft import ShaftConfig, solve_reduction_shaft


def quantities(result):
    weights = np.diff(result.r_edges_m**2)
    return np.array(
        [
            result.cumulative_reaction_mol[-1].sum(),
            result.cumulative_wall_heat_j[-1],
            np.average(result.solid_temperature_k[-1].mean(axis=0), weights=weights),
            np.average(result.gas_temperature_k[-1, -1], weights=weights),
        ]
    )


def experiment(folder, duration=120.0):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    base = AxisymmetricShaftConfig(duration_s=duration, snapshots=7)
    rows = []

    def run(name, config):
        result = solve_axisymmetric_shaft(config)
        values = quantities(result)
        rows.append(
            dict(
                name=name,
                config=asdict(config),
                quantities=values.tolist(),
                diagnostics=result.diagnostics(),
            )
        )
        np.savez_compressed(
            folder / f"{name}.npz",
            z_edges_m=result.z_edges_m,
            r_edges_m=result.r_edges_m,
            time_s=result.time_s,
            state=result.state,
            cumulative_inlet=result.cumulative_inlet,
            cumulative_outlet=result.cumulative_outlet,
            cumulative_wall_heat_j=result.cumulative_wall_heat_j,
            cumulative_reaction_mol=result.cumulative_reaction_mol,
        )
        return result

    # Spatial and temporal studies separate: at each spacing the dt cap is halved
    # with explicit stability additionally enforced by the solver.
    coarse = run("space_coarse", replace(base, cells=24, radial_cells=4, max_step_s=0.025))
    medium = run("space_medium", replace(base, cells=48, radial_cells=8, max_step_s=0.025))
    fine = run("space_fine", replace(base, cells=96, radial_cells=16, max_step_s=0.025))
    # Full-size 192x32 study with lower snapshots and CFL-dictated smaller step.
    finest = run("space_finest", replace(base, cells=192, radial_cells=32, max_step_s=0.025))
    temporal = [
        run(f"time_{i}", replace(base, cells=48, radial_cells=8, max_step_s=dt))
        for i, dt in enumerate((0.1, 0.05, 0.025))
    ]
    uniform_c = replace(base, wall_h_w_m2_k=0, max_step_s=0.025)
    uniform = run("uniform_rz", uniform_c)
    one_d = solve_reduction_shaft(
        ShaftConfig(
            **{k: v for k, v in asdict(uniform_c).items() if k in ShaftConfig.__dataclass_fields__}
        )
    )
    uniform_error = float(
        np.max(
            np.abs(uniform.annular_average_state - one_d.state)
            / np.maximum(1.0, np.abs(one_d.state))
        )
    )

    def errors(results):
        return [
            np.abs(quantities(a) - quantities(b)).tolist()
            for a, b in zip(results[:-1], results[1:], strict=True)
        ]

    report = dict(
        names=[
            "reaction_mol_o",
            "wall_heat_j",
            "mean_solid_temperature_k",
            "outlet_gas_temperature_k",
        ],
        cases=rows,
        spatial_successive_absolute_differences=errors([coarse, medium, fine, finest]),
        temporal_successive_absolute_differences=errors(temporal),
        uniform_rz_vs_1d_max_scaled_error=uniform_error,
        numerical_only=True,
    )
    (folder / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--duration", type=float, default=120.0)
    args = parser.parse_args()
    experiment(args.out, args.duration)
