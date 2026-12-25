"""Civil L-bracket grouped native FEA and LPM; no certified design claims."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_shelf_bracket import (
    BracketConfig,
    affine_patch_test,
    audit,
    diagnostics,
    mesh,
    solve,
)

CASE_NAME = "civil_shelf_bracket"
FIELDS = {"ux_m": "m", "uy_m": "m", "uz_m": "m"}


def config_for(g, o):
    return BracketConfig(**g, **o)


def geometry(r):
    fp = r["points"][r["boundary_faces"]]
    vec = np.cross(fp[:, 1] - fp[:, 0], fp[:, 3] - fp[:, 0])
    return fp.mean(axis=1), vec / np.linalg.norm(vec, axis=1)[:, None]


def native_check(d):
    for k, tol in (
        ("free_residual_relative", 1e-8),
        ("force_relative", 1e-8),
        ("moment_relative", 1e-8),
        ("applied_force_relative", 1e-10),
        ("applied_moment_relative", 1e-10),
        ("volume_relative", 1e-10),
        ("fixed_relative", 1e-12),
        ("energy_relative", 1e-8),
    ):
        if d[k] > tol:
            raise ValueError(f"Native bracket {k}={d[k]} > {tol}")


def export_geometry(c, r, folder):
    # Exact parametric solid in OpenSCAD millimetres, and actual FE mesh
    # boundary OBJ in metres (no invented mesh or smoothing).
    m = 1000
    L = c.mount_m + c.span_m
    (folder / "geometry.scad").write_text(
        "// Civil shelf bracket; millimetres. Exact block union, independent of solution.\n"
        f"union() {{ translate([0,{-c.depth_m * m / 2},0]) cube([{L * m},{c.depth_m * m},{c.arm_m * m}]);\n"
        f"translate([0,{-c.depth_m * m / 2},{c.arm_m * m}]) cube([{c.mount_m * m},{c.depth_m * m},{c.upright_m * m}]); }}\n"
    )
    with (folder / "surface.obj").open("w") as f:
        f.write("# Actual FEA boundary; coordinates in metres. Groups fixed/lidload/free.\n")
        for p in r["points"]:
            f.write("v " + " ".join(f"{x:.17g}" for x in p) + "\n")
        for tag in (0, 1, 2):
            f.write("g " + ("free", "fixed", "loaded")[tag] + "\n")
            for face in r["boundary_faces"][r["boundary_tags"] == tag]:
                f.write("f " + " ".join(str(int(j) + 1) for j in face) + "\n")


def simulate_native(g, o, folder, *, config=None, screen=True):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    p, n = geometry(r)
    q = r["points"]
    y = r["displacement"]
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        groups=r["boundary_tags"],
        mesh_points_m=q,
        hex_connectivity=r["cells"],
        boundary_faces=r["boundary_faces"],
    )
    export_geometry(c, r, folder)
    (folder / "solver_input.json").write_text(json.dumps(asdict(c), indent=2) + "\n")
    (folder / "solver.log").write_text(
        "Native Q1 8-point Gauss sparse direct equilibrium completed.\n"
        + json.dumps(d, indent=2, allow_nan=False)
        + "\n"
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "Native SciPy sparse direct, conforming Q1 full 8-point Gauss 3D elasticity",
                "configuration": asdict(c),
                "diagnostics": d,
                "production_approved": False,
                "scope": "Civil L shelf support, illustrative small-strain isotropic linear elasticity, traction on free arm face, ideal fixed mounting face. No bolt/contact, plasticity, fatigue or allowable loads. Sharp re-entrant corners may make peak stress mesh-sensitive; no point stress qualification.",
                "representation": "Actual nodes, hex connectivity, exposed face tags, strain/stress at all 8 Gauss points, nodal forces/reactions, fixed DOFs and displacement. Native exact block-union OpenSCAD geometry in mm, actual boundary OBJ in metres. Model predicts displacement only; derived mechanics reconstructed independently.",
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
        if (
            not np.array_equal(a["query_m"], r["points"])
            or not np.array_equal(a["target"], r["displacement"])
            or not np.allclose(q, r["points"], rtol=1e-6, atol=1e-8)
            or not np.allclose(target, r["displacement"], rtol=1e-6, atol=1e-10)
        ):
            raise ValueError("Native bracket archive mismatch")
        d = audit(c, r)
        if screen:
            native_check(d)
        return d


def predicted_ledger(c, q, pred):
    p, *_ = mesh(c)
    if not np.allclose(q, p, rtol=1e-6, atol=1e-8):
        raise ValueError("Complete nodal bracket query required")
    return diagnostics(c, pred)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil static L-shaped shelf support elasticity",
        domain="civil structural mechanics",
        fields=FIELDS,
        field_scale=(0.0002, 0.0002, 0.0007),
        characteristic_length_m=0.5,
        tolerance=0.1,
        geometry_params={
            "span_m": (0.3, 0.55),
            "mount_m": (0.08, 0.12),
            "arm_m": (0.065, 0.11),
            "upright_m": (0.18, 0.32),
            "depth_m": (0.09, 0.16),
        },
        operating_params={"E": (60e9, 110e9), "nu": (0.23, 0.34), "traction_pa": (2e5, 7e5)},
        reference={
            "name": "Native sparse 3D Q1 hexahedral structural equilibrium with patch test",
            "implements": "solver",
            "provenance": "Conforming true L geometry and native displacements, Gauss stresses, force/moment/energy, no certification.",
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
    c = BracketConfig()
    results = {}
    for n in (2, 4, 6, 8):
        conf = replace(c, n=n)
        label = f"mesh_{n}"
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        d = audit_native(folder / label / "native_fields.npz", {}, {}, q, y, config=conf)
        results[label] = d
    zero = replace(c, traction_pa=0)
    _, _, q, y = simulate_native({}, {}, folder / "zero_load", config=zero)
    results["zero_load"] = audit_native(
        folder / "zero_load/native_fields.npz", {}, {}, q, y, config=zero
    )
    patch = affine_patch_test(c)
    checks = {}
    for k in (
        "mean_tip_displacement_m",
        "max_displacement_m",
        "constitutive_energy_j",
        "peak_gauss_vm_pa",
    ):
        rel = abs(results["mesh_6"][k] - results["mesh_8"][k]) / max(
            abs(results["mesh_8"][k]), 1e-30
        )
        checks[k] = {"relative_difference": rel, "tolerance": 0.05, "passed": rel <= 0.05}
    d = {
        "resolutions": results,
        "affine_patch_test": patch,
        "checks": checks,
        "scope": "Actual elastic reference only; peak Gauss stress at sharp corners is not qualified. No locked tuning.",
    }
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
