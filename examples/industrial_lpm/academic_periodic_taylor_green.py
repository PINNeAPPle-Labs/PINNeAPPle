"""Academic periodic square incompressible vortex grouped LPM."""

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.academic_periodic_taylor_green import (
    VortexConfig,
    audit,
    diagnostics,
    solve,
)

CASE_NAME = "academic_periodic_taylor_green"
FIELDS = {"u": "1", "v": "1", "pressure": "1"}


def config_for(g, o):
    return VortexConfig(**g, **o)


def geometry(c):
    x = np.linspace(0, c.length, 17)
    p = np.vstack(
        (
            np.column_stack((x, 0 * x, 0 * x)),
            np.column_stack((x, 0 * x + c.length, 0 * x)),
            np.column_stack((0 * x, x, 0 * x)),
            np.column_stack((0 * x + c.length, x, 0 * x)),
        )
    )
    return p, np.repeat([[0.0, -1, 0], [0.0, 1, 0], [-1.0, 0, 0], [1.0, 0, 0]], 17, axis=0)


def targets(r):
    return np.column_stack(
        (r["x"].ravel(), r["y"].ravel(), np.zeros(r["x"].size))
    ), np.column_stack((r["u"].ravel(), r["v"].ravel(), r["pressure"].ravel()))


def native_check(d):
    if d["velocity_relative_l2"] > 0.015 or d["pressure_relative_l2"] > 0.04:
        raise ValueError(f"Native periodic analytic accuracy failed: {d}")
    if (
        max(
            d[k]
            for k in (
                "divergence_relative",
                "pressure_poisson_relative",
                "mean_velocity_scaled",
                "pressure_gauge_scaled",
                "circulation_scaled",
                "enstrophy_increase_scaled",
            )
        )
        > 1e-8
    ):
        raise ValueError(f"Native periodic conservation failed: {d}")
    if (
        max(
            d[k]
            for k in ("semidiscrete_relative_l2", "trajectory_relative_l2", "enstrophy_decay_error")
        )
        > 1e-5
    ):
        raise ValueError("Native independent time reference accuracy failed")


def simulate_native(g, o, folder, *, config=None, screen=True):
    c = config or config_for(g, o)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    p, n = geometry(c)
    q, y = targets(r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        groups=np.zeros(len(p), int),
        boundary_points_m=p,
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "configuration": asdict(c),
                "diagnostics": d,
                "solver": "Native periodic vorticity-streamfunction FDM, conservative skew Arakawa and RK4, discrete pressure Poisson",
                "scope": "Pure academic dimensionless periodic Taylor–Green vortex decay. Not the legacy parabolic inlet/no-slip/outlet channel. Single-mode nonlinear vorticity cancellation, no turbulence or equipment validation.",
                "production_approved": False,
                "representation": "Periodic mathematical square chart edges are not walls. Actual cell grid, vorticity history and final pressure/velocity, z=0 visualization only.",
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    if screen:
        native_check(d)
    return p, n, q, y


def audit_native(path, g, o, q, target, *, config=None, screen=True):
    c = config or config_for(g, o)
    with np.load(path, allow_pickle=False) as a:
        r = {
            k: a[k]
            for k in (
                "x",
                "y",
                "times",
                "vorticity_history",
                "streamfunction",
                "u",
                "v",
                "pressure",
            )
        }
        q2, y = targets(r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-8)
        ):
            raise ValueError("Archived periodic target mismatch")
        d = audit(c, r)
        if screen:
            native_check(d)
        return d


def predicted_ledger(c, predicted):
    return diagnostics(c, *[predicted[:, i].reshape(c.n, c.n) for i in range(3)])


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Academic periodic Taylor–Green vortex",
        domain="dimensionless mathematical periodic incompressible flow",
        fields=FIELDS,
        field_scale=(1.0, 1.0, 0.3),
        characteristic_length_m=1.0,
        tolerance=0.1,
        geometry_params={"length": (5.5, 7.0)},
        operating_params={"amplitude": (0.4, 0.8), "nu": (0.05, 0.12), "duration": (0.5, 1.0)},
        reference={
            "name": "Native periodic vorticity FDM and independent Taylor–Green exact decay",
            "implements": "solver",
            "provenance": "Academic dimensionless periodic chart, no physical device; legacy open boundaries untouched.",
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("Unsafe native label")
        x, n, q, y = simulate_native(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        return pp.lpm.case(spec, points=x, normals=n, query=q, target=y)

    return p, simulate


def run_convergence(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = VortexConfig()
    cases = {f"grid_{n}": replace(c, n=n, steps=4 * n) for n in (8, 16, 32, 64)}
    tc = VortexConfig(length=4.0, amplitude=0.2, nu=0.2, duration=1.5, n=8, steps=12)
    cases.update({f"time_{n}": replace(tc, steps=n) for n in (12, 24, 48, 96)})
    results = {}
    for name, conf in cases.items():
        _, _, q, y = simulate_native({}, {}, folder / name, config=conf, screen=False)
        d = audit_native(
            folder / name / "native_fields.npz", {}, {}, q, y, config=conf, screen=False
        )
        try:
            native_check(d)
            d["native_screen"] = "PASS"
        except ValueError as exc:
            d["native_screen"] = "REJECT"
            d["screen_reason"] = str(exc)
        results[name] = d
    d = {
        "resolutions": results,
        "velocity_mesh_order": [
            float(
                np.log2(
                    results[f"grid_{n}"]["velocity_relative_l2"]
                    / results[f"grid_{2 * n}"]["velocity_relative_l2"]
                )
            )
            for n in (8, 16, 32)
        ],
        "pressure_mesh_order": [
            float(
                np.log2(
                    results[f"grid_{n}"]["pressure_relative_l2"]
                    / results[f"grid_{2 * n}"]["pressure_relative_l2"]
                )
            )
            for n in (8, 16, 32)
        ],
        "time_order": [
            float(
                np.log2(
                    results[f"time_{n}"]["semidiscrete_relative_l2"]
                    / results[f"time_{2 * n}"]["semidiscrete_relative_l2"]
                )
            )
            for n in (12, 24, 48)
        ],
        "scope": "Separate analytic continuum mesh and semidiscrete exponential time controls. Coarse temporal-study spatial errors are retained, not accepted.",
    }
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
