"""Normalized spherical NFW radial Poisson grouped LPM reference."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.academic_nfw_radial import (
    NFWConfig,
    audit,
    learned_diagnostics,
    solve,
)

CASE_NAME = "academic_nfw_radial"
FIELDS = {
    "potential": "dimensionless",
    "enclosed_mass": "dimensionless",
    "radial_derivative": "dimensionless",
}


def config_for(g, o):
    return NFWConfig(**g, **o)


def geometry(c):
    # Actual radial reduction, not fabricated Cartesian 3D field.
    x = np.linspace(0, c.radius, 33)
    p = np.column_stack((x, np.zeros(len(x)), np.zeros(len(x))))
    n = np.tile([0.0, 1.0, 0.0], (len(p), 1))
    n[0] = [-1, 0, 0]
    n[-1] = [1, 0, 0]
    return p, n


def targets(r):
    x = r["center"]
    q = np.column_stack((x, np.zeros(len(x)), np.zeros(len(x))))
    return q, np.column_stack((r["potential"], r["enclosed_center"], r["radial_gradient"]))


def native_check(d):
    for k, tol in (
        ("shell_mass_relative", 1e-7),
        ("face_mass_integral_relative", 1e-7),
        ("independent_total_mass_relative", 1e-7),
        ("local_flux_relative", 1e-10),
        ("flux_mass_relative", 1e-10),
        ("potential_flux_relative", 1e-10),
        ("energy_identity_relative", 1e-10),
        ("potential_exact_relative_l2", 1e-3),
        ("mass_exact_relative_l2", 1e-7),
        ("gradient_exact_relative_l2", 1e-7),
        ("gradient_mass_identity_relative", 1e-10),
        ("central_potential_relative", 1e-3),
        ("potential_monotone_violation", 1e-12),
        ("enclosed_mass_monotone_violation", 1e-12),
    ):
        if d[k] > tol:
            raise ValueError(f"Native radial NFW {k}={d[k]} exceeds {tol}")


def simulate_native(g, o, folder, *, config=None, screen=True):
    c = config_for(g, o) if config is None else config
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
        radial_shell_edges=r["edges"],
        radial_cell_centers=r["center"],
    )
    (folder / "solver_input.json").write_text(json.dumps(asdict(c), indent=2) + "\n")
    (folder / "solver.log").write_text(
        "Native radial finite-volume integration completed.\n"
        + json.dumps(d, indent=2, allow_nan=False)
        + "\n"
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "Native conservative spherical radial Poisson finite volume, Gauss quadrature shell masses",
                "configuration": asdict(c),
                "diagnostics": d,
                "production_approved": False,
                "scope": "Normalized mathematical NFW density; integrable r=0 cusp, no point-density sample or regularization, finite potential and nonzero one-sided radial derivative. Outer gauge from infinite NFW analytic potential, not truncated halo. Spherical radial reduction distinct from legacy Cartesian preset; no halo inference or engineering.",
                "representation": "Radial shell edges, centres, actual shell/enclosed mass, FV flux and potential, radial derivative, central and outer gauge. Generic query_m metadata names only, all normalized coordinates. No physical CAD.",
                "licence": "Apache-2.0",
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
    c = config_for(g, o) if config is None else config
    with np.load(path, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files if k not in ("query_m", "target")}
        q2, y = targets(r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-7)
        ):
            raise ValueError("Native NFW archive mismatch")
        d = audit(c, r)
        if screen:
            native_check(d)
        return d


def predicted_ledger(c, q, pred):
    return learned_diagnostics(c, np.asarray(q)[:, 0], pred)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Academic normalized spherical NFW radial Poisson",
        domain="mathematical radial astrophysics",
        fields=FIELDS,
        field_scale=(12.0, 20.0, 6.0),
        characteristic_length_m=6.0,
        tolerance=0.1,
        geometry_params={"radius": (3.5, 8.5), "rs": (0.75, 1.6)},
        operating_params={"rho_s": (0.7, 1.4), "G": (0.85, 1.15)},
        reference={
            "name": "Native radial finite-volume Poisson, independent NFW analytic potential/mass/gradient",
            "implements": "solver",
            "provenance": "Mathematical normalized spherical interval with true shell geometry; no physical CAD or legacy Cartesian validation.",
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
    c = NFWConfig()
    cases = {f"uniform_{n}": replace(c, cells=n, grading=1.0) for n in (16, 32, 64, 128, 256)}
    cases.update({f"graded_{n}": replace(c, cells=n, grading=1.4) for n in (16, 32, 64, 128, 256)})
    for radius in (3.0, 6.0, 10.0):
        cases[f"domain_{radius}"] = replace(c, radius=radius, cells=256)
    cases["parameter_small_rs"] = replace(c, rs=0.6, rho_s=1.5, G=0.8, cells=256)
    cases["parameter_large_rs"] = replace(c, rs=1.8, rho_s=0.7, G=1.2, cells=256)
    results = {}
    for label, conf in cases.items():
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf, screen=False)
        d = audit_native(
            folder / label / "native_fields.npz", {}, {}, q, y, config=conf, screen=False
        )
        try:
            native_check(d)
            d["native_screen"] = "PASS"
        except ValueError as exc:
            d["native_screen"] = "REJECT"
            d["screen_reason"] = str(exc)
        results[label] = d
    orders = {
        k: [
            float(
                np.log2(
                    results[f"{k}_{n}"]["potential_exact_relative_l2"]
                    / results[f"{k}_{n * 2}"]["potential_exact_relative_l2"]
                )
            )
            for n in (16, 32, 64, 128)
        ]
        for k in ("uniform", "graded")
    }
    d = {
        "resolutions": results,
        "observed_potential_orders": orders,
        "scope": "Separate mathematical mesh/domain/source parameter accuracy; no locked tuning. Coarse native screen failures retained.",
    }
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
