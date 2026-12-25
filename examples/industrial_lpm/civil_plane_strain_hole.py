"""Civil plane strain hole specimen, native Q4 and grouped LPM."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_plane_strain_hole import (
    PlaneStrainConfig,
    affine_patch_test,
    audit,
    diagnostics,
    mesh,
    solve,
)

CASE_NAME = "civil_plane_strain_hole"
FIELDS = {"ux_m": "m", "uy_m": "m"}


def config_for(g, o):
    return PlaneStrainConfig(**g, **o)


def geometry(r):
    fp = r["points"][r["boundary_edges"]]
    d = fp[:, 1] - fp[:, 0]
    normals = (
        np.column_stack((d[:, 1], -d[:, 0], np.zeros(len(d)))) / np.linalg.norm(d, axis=1)[:, None]
    )
    p = fp.mean(axis=1)
    return np.column_stack((p, np.zeros(len(p)))), normals


def targets(r):
    p = r["points"]
    return np.column_stack((p, np.zeros(len(p)))), r["displacement"]


def native_check(d):
    for k, tol in (
        ("free_residual_relative", 1e-8),
        ("force_relative", 1e-8),
        ("moment_relative", 1e-8),
        ("applied_force_relative", 1e-10),
        ("applied_moment_relative", 1e-10),
        ("fixed_relative", 1e-12),
        ("energy_relative", 1e-8),
        ("polygon_area_relative", 1e-10),
    ):
        if d[k] > tol:
            raise ValueError(f"Native plane-strain specimen {k}={d[k]} exceeds {tol}")


def export_geometry(c, r, folder):
    (folder / "geometry.scad").write_text(
        "// Civil plane-strain section in millimetres; exact 2D circle/rectangle difference.\n"
        f"difference() {{ square([{1000 * c.width_m},{1000 * c.height_m}],center=true); circle(r={1000 * c.radius_m},$fn=160); }}\n"
    )
    with (folder / "mesh.obj").open("w") as f:
        f.write("# Actual planar native Q4 mesh in metres; z=0.\n")
        for x, y in r["points"]:
            f.write(f"v {x:.17g} {y:.17g} 0\n")
        for face in r["cells"]:
            f.write("f " + " ".join(str(int(i) + 1) for i in face) + "\n")


def simulate_native(g, o, folder, *, config=None, screen=True):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    p, n = geometry(r)
    q, y = targets(r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        groups=r["boundary_tags"],
        mesh_points_m=q,
        quad_connectivity=r["cells"],
        boundary_edges=r["boundary_edges"],
    )
    export_geometry(c, r, folder)
    (folder / "solver_input.json").write_text(json.dumps(asdict(c), indent=2) + "\n")
    (folder / "solver.log").write_text(
        "Native mapped Q4 full 4-point Gauss sparse direct equilibrium completed.\n"
        + json.dumps(d, indent=2, allow_nan=False)
        + "\n"
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "Native mapped 4-node Q4 Gauss plane-strain elasticity, SciPy sparse direct",
                "configuration": asdict(c),
                "diagnostics": d,
                "production_approved": False,
                "scope": "Civil static small-strain ideal plane-strain section per unit thickness. Left edge fixed, right horizontal traction, inner circular hole/free other sides. Plane strain eps_zz=0, sigma_zz nonzero. No material failure, plane stress, crack evolution or safety certification. Not calibrated to an actual panel.",
                "representation": "Actual 2D mapped quadrilateral nodes/connectivity, edge tags, displacement, Gauss strain/stress order xx/yy/zz/xy, reaction, loads and fixed DOFs. CAD SCAD 2D analytic rectangle minus circle in mm, planar OBJ actual mesh in m.",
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
            or not np.allclose(target, y, rtol=1e-6, atol=1e-10)
        ):
            raise ValueError("Native plane-strain archive mismatch")
        d = audit(c, r)
        if screen:
            native_check(d)
        return d


def predicted_ledger(c, q, pred):
    p, *_ = mesh(c)
    if not np.allclose(q, np.column_stack((p, np.zeros(len(p)))), rtol=1e-6, atol=1e-8):
        raise ValueError("Complete native plane-strain query required")
    return diagnostics(c, pred)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil plane-strain elastic section with circular opening",
        domain="civil structural mechanics",
        fields=FIELDS,
        field_scale=(2e-5, 2e-5),
        characteristic_length_m=0.8,
        tolerance=0.1,
        geometry_params={
            "width_m": (0.65, 1.0),
            "height_m": (0.35, 0.55),
            "radius_m": (0.055, 0.10),
        },
        operating_params={"E": (50e9, 100e9), "nu": (0.2, 0.36), "traction_pa": (4e5, 1.5e6)},
        reference={
            "name": "Native mapped full-integration Q4 plane-strain equilibrium with independent affine patch",
            "implements": "solver",
            "provenance": "Civil mathematical plane-strain section and actual CAD/mesh; no physical field calibration or safety rating.",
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
    c = PlaneStrainConfig()
    cases = {f"mesh_{n}": replace(c, n=n) for n in (4, 8, 16, 24)}
    cases.update(
        {
            "zero_load": replace(c, traction_pa=0),
            "double_modulus": replace(c, E=2 * c.E),
            "double_traction": replace(c, traction_pa=2 * c.traction_pa),
            "zero_poisson": replace(c, nu=0.0),
        }
    )
    results = {}
    for label, conf in cases.items():
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        results[label] = audit_native(
            folder / label / "native_fields.npz", {}, {}, q, y, config=conf
        )
    checks = {}
    for k in (
        "mean_right_displacement_m",
        "maximum_displacement_m",
        "constitutive_energy_j_per_m",
        "peak_gauss_vm_pa",
        "peak_abs_sigma_zz_pa",
    ):
        rel = abs(results["mesh_16"][k] - results["mesh_24"][k]) / max(
            abs(results["mesh_24"][k]), 1e-30
        )
        checks[k] = {"relative_difference": rel, "tolerance": 0.05, "passed": rel <= 0.05}
    d = {
        "resolutions": results,
        "checks": checks,
        "affine_patch_test": affine_patch_test(c),
        "double_modulus_displacement_ratio": results["double_modulus"]["mean_right_displacement_m"]
        / results["mesh_8"]["mean_right_displacement_m"],
        "double_traction_displacement_ratio": results["double_traction"][
            "mean_right_displacement_m"
        ]
        / results["mesh_8"]["mean_right_displacement_m"],
        "scope": "Native numerical refinement and material/load scaling; stress extrema are numerical, not design qualification. No locked tuning.",
    }
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
