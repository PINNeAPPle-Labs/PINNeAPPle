"""Numerical resolution study for nonmatching annular refractory geometry."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.metallurgy.refractory_life import RefractoryConfig, solve_refractory_life
from pinneapple_simulation.metallurgy.refractory_rz import RefractoryRZConfig, solve_refractory_rz

from .refractory_rz import archive_fields, audit_config


def quantities(r):
    c = r.config
    normalized = (np.arange(c.axial_cells) + 0.5) / c.axial_cells
    return np.array(
        [
            r.recession_m[-1].max(),
            r.recession_m[-1].mean(),
            np.interp(c.slag_center_fraction, normalized, r.recession_m[-1]),
            r.remaining_thickness_m[-1].min(),
            r.step_removed_volume_m3.sum() * c.working_density_kg_m3,
            r.cumulative_hot_in_j[-1].sum(),
            r.cumulative_cold_out_j[-1].sum(),
            r.cumulative_removed_energy_j[-1].sum(),
            r.step_hot_surface_k[-1].max(),
            np.interp(c.slag_center_fraction, normalized, r.step_hot_surface_k[-1]),
        ]
    )


def experiment(folder, duration=21600.0):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    base = RefractoryRZConfig(duration_s=duration)
    rows = []

    def run(name, c):
        r = solve_refractory_rz(c)
        path = folder / f"{name}.npz"
        q, y = archive_fields(r, path)
        audit = audit_config(path, c, q, y)
        v = quantities(r)
        rows.append(
            dict(
                name=name,
                config=asdict(c),
                diagnostics=r.diagnostics(),
                independent_closure=audit,
                min_dt_s=float(np.diff(r.time_s).min()),
                max_dt_s=float(np.diff(r.time_s).max()),
                quantities=v.tolist(),
            )
        )
        return v

    coarse = run(
        "space_coarse",
        replace(base, axial_cells=6, working_cells=6, backing_cells=3, max_step_s=5.0),
    )
    medium = run(
        "space_medium",
        replace(base, axial_cells=12, working_cells=12, backing_cells=6, max_step_s=5.0),
    )
    fine = run(
        "space_fine",
        replace(base, axial_cells=24, working_cells=24, backing_cells=12, max_step_s=5.0),
    )
    t0 = run("time_coarse", replace(base, max_step_s=20.0))
    t1 = run("time_medium", replace(base, max_step_s=10.0))
    uniform = replace(base, slag_extra_k=0.0, slag_activity_gain=0.0, max_step_s=5.0)
    old = solve_refractory_life(
        RefractoryConfig(
            **{
                k: v
                for k, v in asdict(uniform).items()
                if k in RefractoryConfig.__dataclass_fields__
            }
        )
    )
    new = solve_refractory_rz(uniform)
    np.testing.assert_allclose(new.time_s, old.time_s, rtol=0, atol=1e-8)
    temp_err = float(np.max(abs(new.temperature_k - old.temperature_k[:, None, :])))
    radius_err = float(np.max(abs(new.inner_radius_m - old.inner_radius_m[:, None])))
    report = dict(
        names=[
            "max_recession_m",
            "mean_recession_m",
            "slag_center_recession_m",
            "min_remaining_m",
            "removed_mass_kg",
            "hot_energy_j",
            "cold_energy_j",
            "removed_energy_j",
            "max_final_surface_k",
            "slag_center_final_surface_k",
        ],
        cases=rows,
        spatial_successive_absolute_differences=[
            abs(coarse - medium).tolist(),
            abs(medium - fine).tolist(),
        ],
        temporal_successive_absolute_differences=[abs(t0 - t1).tolist(), abs(t1 - medium).tolist()],
        uniform_legacy_temperature_max_abs_k=temp_err,
        uniform_legacy_radius_max_abs_m=radius_err,
        numerical_only=True,
    )
    (folder / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--duration", type=float, default=21600.0)
    args = p.parse_args()
    experiment(args.out, args.duration)
