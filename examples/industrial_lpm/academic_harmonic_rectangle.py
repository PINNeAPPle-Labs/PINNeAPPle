"""Mathematical Laplace rectangle on dimensionless coordinates."""

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.academic_harmonic_rectangle import (
    LaplaceConfig,
    audit,
    diagnostics,
    solve,
)

CASE_NAME = "academic_harmonic_rectangle"
FIELDS = {"scalar": "dimensionless"}


def config_for(g, o):
    return LaplaceConfig(**g, **o)


def geometry(c):
    x = np.linspace(0, c.length, 17)
    y = np.linspace(0, c.height, 17)
    p = np.vstack(
        [
            np.column_stack((x, 0 * x, 0 * x)),
            np.column_stack((x, 0 * x + c.height, 0 * x)),
            np.column_stack((0 * y, y, 0 * y)),
            np.column_stack((0 * y + c.length, y, 0 * y)),
        ]
    )
    n = np.repeat([[0.0, -1, 0], [0.0, 1, 0], [-1.0, 0, 0], [1.0, 0, 0]], 17, axis=0)
    return p, n


def targets(r):
    return np.column_stack((r["x"].ravel(), r["y"].ravel(), np.zeros(r["x"].size))), r[
        "scalar"
    ].reshape(-1, 1)


def native_check(d):
    if d["analytic_relative_l2"] > 0.004 or d["analytic_max_error"] > 0.004:
        raise ValueError(f"Native harmonic analytic accuracy failed: {d}")
    if (
        max(
            d[k]
            for k in (
                "boundary_relative",
                "interior_residual_relative",
                "green_relative",
                "net_flux_relative",
                "maximum_principle_violation",
            )
        )
        > 1e-8
    ):
        raise ValueError(f"Native harmonic balance failed: {d}")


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
                "solver": "Sparse anisotropic five-point harmonic finite differences",
                "scope": "Dimensionless mathematical rectangle; supplementary nonzero Dirichlet problem, not a replacement for the legacy zero unit square. Independent separated exact harmonic modes; discrete flux and Green identity; no real physical application.",
                "production_approved": False,
                "representation": "Dimensionless native nodal rectangle with z=0 display only.",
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
        r = {k: a[k] for k in ("x", "y", "scalar")}
        q2, y = targets(r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-7)
        ):
            raise ValueError("Archived harmonic field or target mismatch")
        d = audit(c, r)
        if screen:
            native_check(d)
        return d


def predicted_ledger(c, predicted):
    return diagnostics(c, np.asarray(predicted).reshape(c.ny + 1, c.nx + 1))


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Academic dimensionless harmonic Dirichlet rectangle",
        domain="mathematical elliptic PDE",
        fields=FIELDS,
        field_scale=(1.0,),
        characteristic_length_m=1.0,
        tolerance=0.1,
        geometry_params={"length": (0.8, 1.5), "height": (0.7, 1.3)},
        operating_params={"amplitude": (0.4, 0.9), "contrast": (-0.2, 0.3), "offset": (-0.1, 0.15)},
        reference={
            "name": "Sparse harmonic FDM and independent separated exact solution",
            "implements": "solver",
            "provenance": "Dimensionless mathematical rectangle; original homogeneous zero unit square untouched.",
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
    c = LaplaceConfig(length=1.1, height=1.2)
    cases = {f"grid_{n}": replace(c, nx=n, ny=n) for n in (4, 8, 16, 32, 64, 128)}
    cases["legacy_zero"] = LaplaceConfig(length=1, height=1, amplitude=0, contrast=0, offset=0)
    cases["affine"] = replace(c, amplitude=0)
    results = {}
    for name, conf in cases.items():
        _, _, q, y = simulate_native({}, {}, folder / name, config=conf, screen=False)
        d = audit_native(
            folder / name / "native_fields.npz", {}, {}, q, y, config=conf, screen=False
        )
        try:
            native_check(d)
            d["native_screen"] = "PASS"
        except ValueError as e:
            d["native_screen"] = "REJECT"
            d["screen_reason"] = str(e)
        results[name] = d
    summary = {
        "resolutions": results,
        "observed_orders": [
            float(
                np.log2(
                    results[f"grid_{n}"]["analytic_relative_l2"]
                    / results[f"grid_{2 * n}"]["analytic_relative_l2"]
                )
            )
            for n in (4, 8, 16, 32, 64)
        ],
        "scope": "Independent separated exact solution, zero and affine controls; steady, no temporal convergence.",
    }
    (folder / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary
