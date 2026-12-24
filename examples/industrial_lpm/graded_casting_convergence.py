"""Native graded casting mesh/time resolution study."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.metallurgy.continuous_casting import (
    CastingConfig,
    solve_continuous_casting,
)
from pinneapple_simulation.metallurgy.graded_casting import (
    GradedCastingConfig,
    solve_graded_casting,
)

from .graded_casting import archive_fields, audit_config


def shell_indicator(result, fraction):
    """Centerline depth to solidus at a common normalized axial section.

    Linear interpolation of cell averages; not a resolved interface or safe
    load-bearing shell thickness.
    """
    c = result.config
    t = result.temperature_k[-1]
    z = (result.axes_m[2][1:] + result.axes_m[2][:-1]) / 2
    section = np.apply_along_axis(lambda row: np.interp(fraction * c.length_m, z, row), -1, t)
    vals = []
    for axis, edge in enumerate(result.axes_m[:2]):
        center = (edge[1:] + edge[:-1]) / 2
        mid = (c.ny if axis == 0 else c.nx) // 2
        profile = (
            section[:, mid - 1 : mid + 1].mean(axis=1)
            if axis == 0
            else section[mid - 1 : mid + 1, :].mean(axis=0)
        )
        for p in (profile, profile[::-1]):
            loc = center if p is profile else edge[-1] - center[::-1]
            above = np.flatnonzero(p > c.solidus_k)
            if not len(above):
                depth = edge[-1] / 2
            elif above[0] == 0:
                depth = 0.0
            else:
                j = above[0]
                depth = loc[j - 1] + (c.solidus_k - p[j - 1]) * (loc[j] - loc[j - 1]) / (
                    p[j] - p[j - 1]
                )
            vals.append(float(min(depth, edge[-1] / 2)))
    return vals


def quantities(r):
    return np.array(
        [
            np.average(r.temperature_k[-1], weights=r.cell_volumes_m3),
            r.solid_mass_fraction[-1],
            np.average(1 - r.liquid_fraction[-1, :, :, -1], weights=r.cell_volumes_m3[:, :, -1]),
            r.cumulative_wall_heat_out_j[-1].sum(),
            *shell_indicator(r, 0.2),
            *shell_indicator(r, 0.6),
            *shell_indicator(r, 1.0),
        ]
    )


def experiment(folder, duration=100.0):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    base = GradedCastingConfig(duration_s=duration, snapshots=6)
    rows = []

    def run(name, c):
        r = solve_graded_casting(c)
        query = r.coordinates_m.reshape(-1, 3)
        target = np.column_stack((r.temperature_k[-1].ravel(), r.liquid_fraction[-1].ravel()))
        path = folder / f"{name}.npz"
        archive_fields(r, path, query, target)
        audit = audit_config(path, c, query, target)
        v = quantities(r)
        rows.append(
            dict(
                name=name,
                config=asdict(c),
                diagnostics=r.diagnostics(),
                independent_closure=audit,
                quantities=v.tolist(),
            )
        )
        return v

    coarse = run("space_coarse", replace(base, nx=8, ny=8, nz=20, max_step_s=0.1))
    medium = run("space_medium", replace(base, nx=16, ny=16, nz=40, max_step_s=0.1))
    fine = run("space_fine", replace(base, nx=24, ny=24, nz=60, max_step_s=0.1))
    t0 = run("time_coarse", replace(base, max_step_s=0.4))
    t1 = run("time_medium", replace(base, max_step_s=0.2))
    uniform = replace(
        base,
        nx=8,
        ny=8,
        nz=20,
        transverse_grading=0.0,
        transverse_film_variation=0.0,
        axial_film_variation=0.0,
        max_step_s=0.1,
    )
    legacy = solve_continuous_casting(
        CastingConfig(
            **{k: v for k, v in asdict(uniform).items() if k in CastingConfig.__dataclass_fields__}
        )
    )
    new = solve_graded_casting(uniform)
    assert np.array_equal(legacy.step_time_s, new.step_time_s)
    uniform_error = float(
        np.max(
            np.abs(legacy.enthalpy_j_kg - new.enthalpy_j_kg)
            / np.maximum(1.0, np.abs(legacy.enthalpy_j_kg))
        )
    )
    report = dict(
        names=[
            "volume_mean_temperature_k",
            "solid_mass_fraction",
            "outlet_solid_mass_fraction",
            "wall_energy_j",
            *[
                f"shell_{section}_{face}_m"
                for section in ("mould", "secondary", "exit")
                for face in ("xlo", "xhi", "ylo", "yhi")
            ],
        ],
        cases=rows,
        spatial_successive_absolute_differences=[
            abs(coarse - medium).tolist(),
            abs(medium - fine).tolist(),
        ],
        temporal_successive_absolute_differences=[abs(t0 - t1).tolist(), abs(t1 - medium).tolist()],
        uniform_legacy_scaled_enthalpy_error=uniform_error,
        numerical_only=True,
    )
    (folder / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--duration", type=float, default=100.0)
    args = p.parse_args()
    experiment(args.out, args.duration)
