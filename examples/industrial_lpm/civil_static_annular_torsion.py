"""Civil stationary annular torsion laboratory coupon grouped LPM."""

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_static_annular_torsion import (
    TorsionConfig,
    audit,
    diagnostics,
    solve,
)

CASE_NAME = "civil_static_annular_torsion"
FIELDS = {"ux_m": "m", "uy_m": "m", "uz_m": "m"}


def config_for(g, o):
    return TorsionConfig(**g, **o)


def geometry(c, r):
    p = r["points"]
    rad = np.linalg.norm(p[:, :2], axis=1)
    n = np.zeros_like(p)
    for radius, sgn in ((c.inner, -1), (c.outer, 1)):
        mask = np.isclose(rad, radius)
        n[mask, :2] = sgn * p[mask, :2] / rad[mask, None]
    n[np.isclose(p[:, 2], 0), 2] = -1
    n[np.isclose(p[:, 2], c.length), 2] = 1
    mask = np.linalg.norm(n, axis=1) > 0
    return p[mask], n[mask] / np.linalg.norm(n[mask], axis=1)[:, None]


def targets(r):
    return r["points"], r["displacement"]


def write_geometry(c, r, folder):
    # Mesh-matched faceted annulus extruded in mm, no unverified CAD features.
    th = 2 * np.pi * np.arange(c.nt) / c.nt

    def poly(rad):
        return ",".join(
            f"[{1000 * rad * np.cos(t):.12g},{1000 * rad * np.sin(t):.12g}]" for t in th
        )

    (folder / "annular_coupon.scad").write_text(
        f"// Actual native faceted civil annulus, mm\nlinear_extrude(height={1000 * c.length:.12g}) difference() {{ polygon(points=[{poly(c.outer)}]); polygon(points=[{poly(c.inner)}]); }}\n"
    )
    # Extract actual boundary quads from hexahedra, never create unrelated render geometry.
    local = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
    faces = {}
    for cell in r["cells"]:
        for face in local:
            idx = tuple(int(cell[i]) for i in face)
            key = tuple(sorted(idx))
            if key in faces:
                faces[key] = None
            else:
                faces[key] = idx
    (folder / "native_surface.obj").write_text(
        "# Native boundary Q4 facets, metres\n"
        + "".join(f"v {x:.16g} {y:.16g} {z:.16g}\n" for x, y, z in r["points"])
        + "".join(
            "f " + " ".join(str(i + 1) for i in face) + "\n"
            for face in faces.values()
            if face is not None
        )
    )


def native_check(d):
    if (
        max(
            d[k]
            for k in (
                "free_residual_relative",
                "force_relative",
                "moment_relative",
                "applied_force_relative",
                "applied_moment_relative",
                "fixed_relative",
                "energy_relative",
                "volume_relative",
            )
        )
        > 1e-8
    ):
        raise ValueError(f"Native torsion balance failed: {d}")
    if max(d["twist_relative"], d.get("circular_solution_relative_l2", 0)) > 0.06:
        raise ValueError("Circular Saint Venant comparison failed")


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
                "solver": "Native mapped Q1 3D annular full eight-point Gauss elasticity and consistent face traction",
                "scope": "Ordinary civil stationary low static load coupling material coupon, fixed base, low torsion and axial tension, free inner/outer surfaces. No rotation dynamics, contact, fatigue, fracture, machinery/structural rating or propulsion.",
                "production_approved": False,
                "representation": "Actual faceted annular hexahedral mesh, boundary OBJ and exact mesh-matched polygon annulus SCAD, full native displacements/Gauss strain/stress and loads/reactions.",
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
                "top_faces",
                "displacement",
                "strain",
                "stress",
                "applied_force",
                "reaction",
                "fixed_dofs",
                "gauss_det",
            )
        }
        if (
            not np.array_equal(a["query_m"], r["points"])
            or not np.array_equal(a["target"], r["displacement"])
            or not np.allclose(q, r["points"], rtol=1e-6, atol=1e-8)
            or not np.allclose(target, r["displacement"], rtol=1e-6, atol=1e-11)
        ):
            raise ValueError("Archived torsion target mismatch")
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
        title="Civil stationary annular torsion material coupon",
        domain="civil static coupling material test",
        fields=FIELDS,
        field_scale=(2e-5, 2e-5, 1e-5),
        characteristic_length_m=0.24,
        tolerance=0.1,
        geometry_params={"inner": (0.018, 0.028), "outer": (0.042, 0.055), "length": (0.20, 0.32)},
        operating_params={
            "E": (50e9, 100e9),
            "nu": (0.18, 0.32),
            "torque": (15.0, 35.0),
            "axial_force": (100.0, 350.0),
        },
        reference={
            "name": "Native mapped Q1 annular elasticity and independent circular Saint-Venant control",
            "implements": "solver",
            "provenance": "Ordinary civil stationary material coupon, small static load; no machinery rating or propulsion.",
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
    c = TorsionConfig()
    cases = {
        f"grid_{n}": replace(c, nt=n, nr=i + 2, nz=4 + 2 * i)
        for i, n in enumerate((12, 24, 36, 48))
    }
    cases["pure_torsion"] = replace(c, axial_force=0)
    cases["combined_nu0"] = replace(c, nu=0)
    cases["zero_load"] = replace(c, torque=0, axial_force=0)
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
    for key in ("tip_twist_rad", "mean_axial_displacement_m", "strain_energy_j"):
        a, b = results["grid_36"][key], results["grid_48"][key]
        change = abs(a - b) / max(abs(b), 1e-20)
        gates[key] = {"relative_change": change, "threshold": 0.03, "passed": change <= 0.03}
    d = {
        "resolutions": results,
        "sensitivity": gates,
        "scope": "Static civil coupon; circular ideal verification separate from polygon mesh and clamped axial Poisson effects. No time or fatigue qualification.",
    }
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
