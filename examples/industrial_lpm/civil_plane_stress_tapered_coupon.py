"""Civil plane-stress tapered material coupon grouped LPM."""

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_plane_stress_tapered_coupon import (
    ThinCouponConfig,
    affine_patch,
    audit,
    diagnostics,
    solve,
)

CASE_NAME = "civil_plane_stress_tapered_coupon"
FIELDS = {"ux_m": "m", "uy_m": "m"}


def config_for(g, o):
    return ThinCouponConfig(**g, **o)


def geometry(c, r):
    p = r["points"]
    xy = p[np.unique(r["boundary_edges"])]
    points = np.vstack(
        [np.column_stack((xy, np.full(len(xy), z))) for z in (-c.thickness / 2, c.thickness / 2)]
    )
    return points, np.repeat([[0.0, 0, -1], [0.0, 0, 1]], len(xy), axis=0)


def targets(r):
    p = r["points"]
    return np.column_stack((p, np.zeros(len(p)))), r["displacement"]


def write_geometry(c, r, folder):
    p = r["points"]
    cells = r["cells"]
    boundary = p[r["boundary_edges"][:, 0]]
    # SCAD reproduces exact piecewise-linear native outline, mm, physical thickness.
    points = ",\n".join(f"[{x * 1000:.12g},{y * 1000:.12g}]" for x, y in boundary)
    (folder / "coupon.scad").write_text(
        f"// Native piecewise-linear civil thin coupon outline, mm\nlinear_extrude(height={c.thickness * 1000:.12g}, center=true) polygon(points=[\n{points}\n]);\n"
    )
    (folder / "native_midplane.obj").write_text(
        "# Actual solved midplane Q4 mesh, metres\n"
        + "".join(f"v {x:.16g} {y:.16g} 0\n" for x, y in p)
        + "".join("f " + " ".join(str(i + 1) for i in cell) + "\n" for cell in cells)
    )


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
                "applied_force_relative",
                "applied_moment_relative",
                "area_relative",
                "sigma_zz_relative",
                "constitutive_relative",
                "epsilon_zz_relative",
            )
        )
        > 1e-8
    ):
        raise ValueError(f"Native plane stress balance failed: {d}")
    if d.get("rectangular_exact_relative", 0) > 1e-8:
        raise ValueError("Rectangular uniaxial limit failed")


def simulate_native(g, o, folder, *, config=None, screen=True):
    c = config or config_for(g, o)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    p, n = geometry(c, r)
    q, y = targets(r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        groups=np.zeros(len(p), int),
        boundary_points_m=p,
    )
    write_geometry(c, r, folder)
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "configuration": asdict(c),
                "diagnostics": d,
                "solver": "Shared native mapped Q4 full-integration operator, plane-stress constitutive law and actual thickness",
                "scope": "Civil thin tapered material coupon; fixed bottom, vertical distributed top traction, free sides, linear small strain. plane stress sigma_zz=0, epsilon_zz reconstructed; no failure, plasticity, crack, safety rating or through-thickness gradients.",
                "production_approved": False,
                "representation": "Actual tapered midplane Q4 mesh, surface context, extruded exact discretized polygon SCAD, native displacement and Gauss strain/stress/out-of-plane strain/reactions.",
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
                "points",
                "cells",
                "boundary_edges",
                "boundary_tags",
                "displacement",
                "strain",
                "stress",
                "epsilon_zz",
                "applied_force",
                "reaction",
                "fixed_dofs",
                "gauss_det",
            )
        }
        q2, y = targets(r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-11)
        ):
            raise ValueError("Archived thin coupon targets mismatch")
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
        title="Civil thin tapered laboratory tensile coupon",
        domain="civil plane stress elasticity",
        fields=FIELDS,
        field_scale=(1e-5, 2e-5),
        characteristic_length_m=0.35,
        tolerance=0.1,
        geometry_params={
            "length": (0.30, 0.45),
            "grip_width": (0.085, 0.13),
            "gauge_ratio": (0.6, 0.8),
            "thickness": (0.0015, 0.003),
        },
        operating_params={"E": (50e9, 100e9), "nu": (0.18, 0.32), "traction_pa": (1e6, 2e6)},
        reference={
            "name": "Native mapped Q4 plane stress and independent 3D constitutive/affine controls",
            "implements": "solver",
            "provenance": "Ordinary civil thin tensile material coupon; no failure qualification.",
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
    c = ThinCouponConfig()
    cases = {f"grid_{n}": replace(c, n=n) for n in (4, 8, 12, 16)}
    cases["rectangular_nu0"] = replace(c, gauge_ratio=1, nu=0)
    cases["zero_load"] = replace(c, traction_pa=0)
    cases["double_thickness"] = replace(c, thickness=2 * c.thickness)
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
    for key in (
        "mean_top_displacement_m",
        "max_displacement_m",
        "strain_energy_j",
        "mean_epsilon_zz",
        "peak_gauss_sigma_yy_pa",
    ):
        a, b = results["grid_12"][key], results["grid_16"][key]
        change = abs(a - b) / max(abs(b), 1e-20)
        gates[key] = {"relative_change": change, "threshold": 0.04, "passed": change <= 0.04}
    d = {
        "resolutions": results,
        "sensitivity": gates,
        "affine_patch": affine_patch(c),
        "scope": "Civil thin tapered material coupon global sensitivity and independent affine/rectangular controls; no safety qualification or local corner singular stress convergence.",
    }
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
