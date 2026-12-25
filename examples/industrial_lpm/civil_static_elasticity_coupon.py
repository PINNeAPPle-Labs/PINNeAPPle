"""Native 3D static civil material coupon and grouped LPM."""

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_static_elasticity_coupon import (
    CouponConfig,
    audit,
    diagnostics,
    solve,
)

CASE_NAME = "civil_static_elasticity_coupon"
FIELDS = {"ux_m": "m", "uy_m": "m", "uz_m": "m"}


def config_for(g, o):
    return CouponConfig(**g, **o)


def geometry(c, r):
    p = r["points"]
    h = np.array([c.width / 2, c.depth / 2])
    normals = np.zeros_like(p)
    for j in (0, 1):
        normals[np.isclose(p[:, j], -h[j]), j] = -1
        normals[np.isclose(p[:, j], h[j]), j] = 1
    normals[np.isclose(p[:, 2], 0), 2] = -1
    normals[np.isclose(p[:, 2], c.length), 2] = 1
    mask = np.linalg.norm(normals, axis=1) > 0
    return p[mask], normals[mask] / np.linalg.norm(normals[mask], axis=1)[:, None]


def native_check(d):
    if (
        max(
            d[k]
            for k in (
                "free_residual_relative",
                "force_relative",
                "moment_relative",
                "fixed_relative",
                "energy_relative",
                "mean_axial_stress_relative",
            )
        )
        > 1e-7
    ):
        raise ValueError(f"Native elasticity balance failed: {d}")
    if d.get("affine_relative_l2", 0) > 1e-8:
        raise ValueError("Native affine exact control failed")


def simulate_native(g, o, folder, *, config=None, screen=True):
    c = config or config_for(g, o)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    p, n = geometry(c, r)
    q, y = r["points"], r["displacement"]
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
                "solver": "Native 3D Q1 hexahedral elasticity full eight-point Gauss",
                "scope": "Ordinary static civil material laboratory coupon only, fixed base and uniformly distributed low compressive traction at top. Homogeneous small-strain isotropic elasticity; no buckling, failure, plasticity, certification or aircraft/equipment design.",
                "production_approved": False,
                "representation": "Full 3D rectangular coupon Q1 native points, cells, displacement, Gauss strain/stress, reactions.",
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
        r = {k: a[k] for k in ("points", "cells", "displacement", "strain", "stress", "reaction")}
        if (
            not np.array_equal(a["query_m"], r["points"])
            or not np.array_equal(a["target"], r["displacement"])
            or not np.allclose(q, r["points"], rtol=1e-6, atol=1e-8)
            or not np.allclose(target, r["displacement"], rtol=1e-6, atol=1e-11)
        ):
            raise ValueError("Archived coupon target mismatch")
        d = audit(c, r)
        if screen:
            native_check(d)
        return d


def predicted_ledger(c, predicted):
    return diagnostics(c, predicted)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil static 3D material coupon elasticity",
        domain="civil laboratory material test",
        fields=FIELDS,
        field_scale=(1e-5, 1e-5, 1e-4),
        characteristic_length_m=0.6,
        tolerance=0.1,
        geometry_params={"width": (0.10, 0.18), "depth": (0.08, 0.14), "length": (0.5, 0.85)},
        operating_params={"E": (50e9, 100e9), "nu": (0.18, 0.32), "pressure": (1e6, 3e6)},
        reference={
            "name": "Native Q1 3D FEA and independent affine/constitutive controls",
            "implements": "solver",
            "provenance": "Civil static rectangular coupon, linear isotropic small strain; separate supplementary legacy test.",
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
    c = CouponConfig()
    cases = {f"grid_{n}": replace(c, nx=n, ny=n, nz=3 * n) for n in (2, 4, 6, 8)}
    cases["affine_nu0"] = replace(c, nu=0)
    cases["zero_load"] = replace(c, pressure=0)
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
    gates = {}
    for key in ("mean_top_compression_m", "constitutive_energy_j", "maximum_displacement_m"):
        a, b = results["grid_6"][key], results["grid_8"][key]
        change = abs(a - b) / max(abs(b), 1e-20)
        gates[key] = {"relative_change": change, "threshold": 0.02, "passed": change <= 0.02}
    summary = {
        "resolutions": results,
        "sensitivity": gates,
        "scope": "Static manufactured affine limit at nu=0; clamped nonzero Poisson is separate and not assumed uniformly uniaxial. No temporal refinement.",
    }
    (folder / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary
