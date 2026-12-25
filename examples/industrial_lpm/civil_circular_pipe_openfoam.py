"""Ordinary civil laminar circular pipe native OpenFOAM campaign."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_circular_pipe_openfoam import (
    LIMITATIONS,
    PipeConfig,
    diagnostics,
    exact_velocity,
    load_native,
    run_case,
)

CASE_NAME = "civil_circular_pipe_openfoam"
FIELDS = {"ux_m_s": "m/s", "uy_m_s": "m/s", "uz_m_s": "m/s", "pressure_pa": "Pa"}


def config_for(g, o):
    return PipeConfig(**g, **o)


def geometry(r):
    i = r["patch_id"] > 0
    return r["face_centers_m"][i], r["face_area_vector_m2"][i] / r["face_area_m2"][i, None]


def targets(r):
    return r["centers_m"], np.column_stack((r["velocity_m_s"][-1], r["pressure_pa"][-1]))


def native_check(d):
    for k, tol in (
        ("local_mass_relative", 1e-6),
        ("global_mass_relative", 1e-8),
        ("wall_flux_relative", 1e-8),
        ("inlet_bc_relative", 1e-10),
        ("wall_bc_relative", 1e-12),
        ("outlet_pressure_relative", 1e-12),
        ("inlet_outlet_relative", 1e-8),
        ("inlet_analytic_Q_relative", 0.05),
        ("outlet_analytic_Q_relative", 0.05),
        ("velocity_exact_relative_l2", 0.10),
        ("pressure_gradient_relative", 0.15),
        ("pressure_exact_relative_l2", 0.15),
    ):
        if d[k] > tol:
            raise ValueError(f"Native circular pipe {k}={d[k]} exceeds {tol}")


def export_geometry(c, r, folder):
    (folder / "geometry.scad").write_text(
        "// Civil water pipe fluid domain, millimetres; exact cylinder.\n"
        f"rotate([0,90,0]) cylinder(h={1000 * c.length_m:.17g},r={1000 * c.radius_m:.17g},$fn=128);\n"
    )
    with (folder / "surface.obj").open("w") as f:
        f.write("# Actual O-grid FE/FV boundary in metres; groups inlet/outlet/wall.\n")
        for p in r["points_m"]:
            f.write("v " + " ".join(f"{v:.17g}" for v in p) + "\n")
        for tag in (1, 2, 3):
            f.write("g " + ("inlet", "outlet", "wall")[tag - 1] + "\n")
            for face in r["faces"][r["patch_id"] == tag]:
                f.write("f " + " ".join(str(int(j) + 1) for j in face) + "\n")


def simulate_native(g, o, folder, *, config=None, screen=True):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    run_case(c, folder / "foam")
    r = load_native(c, folder / "foam")
    d = diagnostics(c, r)
    p, n = geometry(r)
    q, y = targets(r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        groups=r["patch_id"][r["patch_id"] > 0],
        mesh_points_m=r["points_m"],
        faces=r["faces"],
        owner=r["owner"],
        neighbor=r["neighbor"],
    )
    export_geometry(c, r, folder)
    (folder / "solver_input.json").write_text(json.dumps(asdict(c), indent=2) + "\n")
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "OpenFOAM v1912 icoFoam transient 3D PISO, five-block circular O-grid",
                "configuration": asdict(c),
                "diagnostics": d,
                "production_approved": False,
                "scope": LIMITATIONS,
                "derived_length_m": c.length_m,
                "mean_velocity_m_s": c.Umean,
                "actual_end_time_s": c.end_time,
                "representation": "Actual pipe mesh faces/owner/neighbour and volumetric cell centers, face area vector, half/final velocity, pressure Pa (native kinematic pressure times density), face flux, inlet/outlet/wall boundary fields. Exact cylinder CAD .scad mm and actual faceted boundary .obj m. Native case dictionaries/logs in foam.",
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
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-10)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-9)
        ):
            raise ValueError("Native pipe archive mismatch")
        d = diagnostics(c, r)
        if screen:
            native_check(d)
        return d


def predicted_ledger(c, path, q, p):
    with np.load(path, allow_pickle=False) as a:
        v = a["volumes_m3"]
        centers = a["centers_m"]
    q = np.asarray(q)
    p = np.asarray(p)
    if (
        p.shape != (len(centers), 4)
        or not np.all(np.isfinite(p))
        or not np.allclose(q, centers, rtol=1e-6, atol=1e-10)
    ):
        raise ValueError("Full finite native pipe cell-center values required")
    # Cell-centre flux estimate through each actual polygonal cross-section,
    # not native PISO face flux; no predicted wall/face field to verify.
    nx = 2 * c.n
    dx = c.length_m / nx
    index = np.rint(q[:, 0] / dx - 0.5).astype(int)
    if np.min(index) < 0 or np.max(index) >= nx:
        raise ValueError("Invalid native axial planes")
    Q = np.bincount(index, weights=p[:, 0] * v / dx, minlength=nx)
    ref_Q = np.pi * c.radius_m**2 * c.Umean
    grad = -np.polyfit(q[:, 0], p[:, 3], 1, w=np.sqrt(v))[0]
    return {
        "section_flow_relative": float(np.max(abs(Q - ref_Q)) / ref_Q),
        "section_flow_variation_relative": float(np.ptp(Q) / ref_Q),
        "bulk_section_flow_relative": float(np.max(abs(Q[2:-2] - ref_Q)) / ref_Q),
        "pressure_gradient_relative": float(abs(grad - c.exact_gradient) / c.exact_gradient),
        "transverse_velocity_relative": float(
            np.linalg.norm(p[:, 1:3] * np.sqrt(v[:, None]))
            / np.linalg.norm(exact_velocity(c, q) * np.sqrt(v))
        ),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil circular straight water-pipe OpenFOAM laminar",
        domain="civil water piping CFD",
        fields=FIELDS,
        field_scale=(0.02, 0.02, 0.02, 1.0),
        characteristic_length_m=0.04,
        tolerance=0.1,
        geometry_params={"radius_m": (0.002, 0.0045), "length_over_radius": (12.0, 18.0)},
        operating_params={"reynolds": (20.0, 60.0)},
        reference={
            "name": "Actual circular O-grid OpenFOAM icoFoam with independent Hagen–Poiseuille",
            "implements": "solver",
            "provenance": "Civil straight circular fluid volume and actual native face flux, wall, pressure and geometry. Legacy pressure-gradient boundary not validated.",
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
    c = PipeConfig()
    cases = {f"mesh_{n}": replace(c, n=n) for n in (6, 10, 14)}
    cases.update({f"time_{s}": replace(c, n=10, steps=s) for s in (80, 160, 320)})
    cases["long_duration"] = replace(c, n=10, duration_tau=2.4, steps=320)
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
        (folder / "results_partial.json").write_text(
            json.dumps(results, indent=2, allow_nan=False) + "\n"
        )
    checks = {}
    for k in ("flow_m3_s", "pressure_drop_pa", "peak_velocity_m_s"):
        for label, a, b, tol in (
            ("mesh", "mesh_10", "mesh_14", 0.05),
            ("time", "time_160", "time_320", 0.03),
        ):
            v = abs(results[a][k] - results[b][k]) / max(abs(results[b][k]), 1e-30)
            checks[label + "_" + k] = {
                "relative_difference": v,
                "tolerance": tol,
                "passed": v <= tol,
            }
    d = {
        "resolutions": results,
        "checks": checks,
        "scope": "True physical circular mesh, separate independent Hagen–Poiseuille comparison and numerical refinement. Finite time and inlet/outlet contract distinct from legacy. No locked tuning.",
    }
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
