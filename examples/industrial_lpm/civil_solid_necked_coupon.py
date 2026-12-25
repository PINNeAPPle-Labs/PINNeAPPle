"""Civil unpressurized grooved solid tensile material coupon."""

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_solid_necked_coupon import (
    LIMITATIONS,
    NeckedCouponConfig,
    audit,
    diagnostics,
    mesh,
    solve,
)

CASE_NAME = "civil_solid_necked_coupon"
FIELDS = {"radial_displacement_m": "m", "axial_displacement_m": "m"}
KEYS = (
    "volume_relative",
    "applied_force_relative",
    "axial_force_relative",
    "free_weak_relative",
    "energy_relative",
    "constraint_relative",
    "constitutive_relative",
)


def config_for(g, o):
    return NeckedCouponConfig(nr=8, nz=48, **g, **o)


def profile(c):
    p, _ = mesh(c)
    outer = p[-(c.nz + 1) :]
    return np.vstack(([0.0, 0.0], outer, [0.0, c.height_m]))


def geometry(c):
    # Actual revolved solid external surface and two non-degenerate cap fans.
    outline = profile(c)[1:-1]
    theta = np.arange(32) * 2 * np.pi / 32
    cs, sn = np.cos(theta), np.sin(theta)
    dr = np.gradient(outline[:, 0], outline[:, 1])
    p = []
    normals = []
    faces = []
    for i, (rad, z) in enumerate(outline):
        p.extend(np.column_stack([rad * cs, rad * sn, np.full(32, z)]))
        normal = np.column_stack([cs, sn, np.full(32, -dr[i])])
        normals.extend(normal / np.linalg.norm(normal, axis=1)[:, None])
        if i:
            for j in range(32):
                k = (j + 1) % 32
                a = (i - 1) * 32 + j
                b = (i - 1) * 32 + k
                c0 = i * 32 + j
                d = i * 32 + k
                faces.extend([(a, b, d), (a, d, c0)])
    bottom = len(p)
    top = bottom + 1
    p.extend([[0.0, 0.0, 0.0], [0.0, 0.0, c.height_m]])
    normals.extend([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]])
    last = (len(outline) - 1) * 32
    for j in range(32):
        k = (j + 1) % 32
        faces.extend([(bottom, k, j), (top, last + j, last + k)])
    return np.asarray(p), np.asarray(normals), np.asarray(faces)


def targets(r):
    p = r["nodes_rz_m"]
    return np.column_stack((p[:, 0], np.zeros(len(p)), p[:, 1])), r["displacement_m"]


def native_check(d):
    if max(v for k, v in d.items() if k.endswith("_relative")) > 1e-8 or d["max_strain"] > 0.005:
        raise ValueError(f"Native civil solid tensile coupon screen failed: {d}")


def simulate_native(g, o, folder, *, config=None, screen=True):
    c = config or config_for(g, o)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    p, n, f = geometry(c)
    q, y = targets(r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        vertices_m=p,
        surface_triangles=f,
        groups=np.zeros(len(p), int),
    )
    outline = profile(c)
    points = ",".join(f"[{a * 1000:.12g},{b * 1000:.12g}]" for a, b in outline)
    (folder / "coupon.scad").write_text(
        "// Actual axisymmetric discretized meridian, mm; no helical thread\nrotate_extrude($fn=32) polygon(points=["
        + points
        + "]);\n"
    )
    (folder / "surface.obj").write_text(
        "# Actual revolved native meridian faceted surface, metres\n"
        + "".join(f"v {a:.16g} {b:.16g} {d:.16g}\n" for a, b, d in p)
        + "".join("f " + " ".join(str(i + 1) for i in row) + "\n" for row in f)
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "configuration": asdict(c),
                "diagnostics": d,
                "solver": "Native sparse 3x3 quadrature axisymmetric Q4 elasticity, physical 2pi*r weight, shared Lamé and recovery",
                "scope": LIMITATIONS
                + " Original proprietary TC50 PIN is untouched, not validated, and not mapped.",
                "licence": "Apache-2.0",
                "production_approved": False,
                "query_semantics": "Actual meridian coordinates (r,0,z), no full 3D volumetric mesh; revolved geometry context.",
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    (folder / "solver_input.json").write_text(json.dumps(asdict(c), indent=2) + "\n")
    (folder / "solver.log").write_text(
        "Native civil solid tensile Q4 solve\n" + json.dumps(d, indent=2, allow_nan=False) + "\n"
    )
    if screen:
        native_check(d)
    return p[::5], n[::5], q, y


def audit_native(path, g, o, q, target, *, config=None, screen=True):
    c = config or config_for(g, o)
    with np.load(path, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files if k not in ("query_m", "target")}
        q2, y = targets(r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-9)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-11)
        ):
            raise ValueError("Archived native target mismatch")
        d = audit(c, r)
    if screen:
        native_check(d)
    return d


def predicted_ledger(c, q, predicted):
    p, _ = mesh(c)
    expected = np.column_stack([p[:, 0], np.zeros(len(p)), p[:, 1]])
    if np.asarray(predicted).shape != p.shape or not np.allclose(q, expected, rtol=1e-6, atol=1e-9):
        raise ValueError("Complete solid coupon meridian query required")
    return diagnostics(c, predicted)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil unpressurized solid necked material tensile coupon",
        domain="civil stationary material laboratory elasticity",
        fields=FIELDS,
        field_scale=(2e-7, 2e-6),
        characteristic_length_m=0.10,
        tolerance=0.10,
        geometry_params={
            "radius_m": (0.015, 0.022),
            "height_m": (0.075, 0.105),
            "neck_m": (0.001, 0.0028),
        },
        operating_params={
            "young_pa": (45e9, 90e9),
            "poisson": (0.22, 0.36),
            "traction_pa": (0.3e6, 1.0e6),
        },
        reference={
            "name": "Native r-weighted axisymmetric Q4 and exact smooth solid cylinder limit",
            "implements": "solver",
            "provenance": LIMITATIONS,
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
    c = NeckedCouponConfig()
    cases = {
        f"grid_{nr}_{nz}": replace(c, nr=nr, nz=nz)
        for nr, nz in ((4, 16), (8, 32), (12, 48), (16, 64), (24, 96))
    }
    cases.update(smooth=replace(c, neck_m=0), zero=replace(c, traction_pa=0))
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
    for key in ("elastic_energy_j", "top_mean_displacement_m", "peak_gauss_stress_pa", "volume_m3"):
        a, b = results["grid_16_64"][key], results["grid_24_96"][key]
        change = abs(a - b) / max(abs(b), 1e-20)
        gates[key] = {"relative_change": change, "threshold": 0.05, "passed": change <= 0.05}
    d = {"resolutions": results, "sensitivity": gates, "scope": LIMITATIONS}
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
