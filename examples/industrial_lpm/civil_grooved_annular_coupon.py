"""Civil unpressurized grooved annular material coupon."""

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_grooved_annular_coupon import (
    LIMITATIONS,
    GroovedCouponConfig,
    audit,
    diagnostics,
    mesh,
    solve,
)

CASE_NAME = "civil_grooved_annular_coupon"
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
    return GroovedCouponConfig(nr=12, nz=72, **g, **o)


def profile(c):
    p, _ = mesh(c)
    ids = np.arange(len(p)).reshape(c.nr + 1, c.nz + 1)
    return p[np.r_[ids[:-1, 0], ids[-1, :-1], ids[:0:-1, -1], ids[0, :0:-1]]]


def geometry(c):
    outline = profile(c)
    t = np.arange(32) * 2 * np.pi / 32
    cs = np.cos(t)
    sn = np.sin(t)
    x = []
    n = []
    faces = []
    for a, b in zip(outline, np.roll(outline, -1, axis=0), strict=True):
        dr, dz = b - a
        norm = np.hypot(dr, dz)
        nr, nz = dz / norm, -dr / norm
        offset = len(x)
        x.extend(np.column_stack((a[0] * cs, a[0] * sn, np.full(32, a[1]))))
        x.extend(np.column_stack((b[0] * cs, b[0] * sn, np.full(32, b[1]))))
        n.extend(np.tile(np.column_stack((nr * cs, nr * sn, np.full(32, nz))), (2, 1)))
        for j in range(32):
            k = (j + 1) % 32
            faces.extend(
                (
                    (offset + j, offset + k, offset + 32 + k),
                    (offset + j, offset + 32 + k, offset + 32 + j),
                )
            )
    return np.asarray(x), np.asarray(n), np.asarray(faces)


def targets(r):
    p = r["nodes_rz_m"]
    return np.column_stack((p[:, 0], np.zeros(len(p)), p[:, 1])), r["displacement_m"]


def native_check(d):
    if max(v for k, v in d.items() if k.endswith("_relative")) > 1e-8 or d["max_strain"] > 0.005:
        raise ValueError(f"Native civil annular coupon screen failed: {d}")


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
                "scope": LIMITATIONS,
                "production_approved": False,
                "query_semantics": "Actual meridian coordinates (r,0,z), no full 3D volumetric mesh; revolved geometry context.",
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    if screen:
        native_check(d)
    return p[::13], n[::13], q, y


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


def predicted_ledger(c, predicted):
    return diagnostics(c, predicted)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil unpressurized rounded annular relief coupon",
        domain="civil stationary material laboratory elasticity",
        fields=FIELDS,
        field_scale=(3e-7, 2e-6),
        characteristic_length_m=0.10,
        tolerance=0.10,
        geometry_params={
            "radius_m": (0.024, 0.035),
            "wall_m": (0.011, 0.017),
            "height_m": (0.085, 0.125),
            "relief_m": (0.0008, 0.002),
        },
        operating_params={
            "young_pa": (45e9, 90e9),
            "poisson": (0.22, 0.36),
            "pressure_pa": (0.5e6, 1.5e6),
        },
        reference={
            "name": "Native r-weighted axisymmetric Q4 and exact smooth annulus limit",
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
    c = GroovedCouponConfig()
    cases = {
        f"grid_{nr}_{nz}": replace(c, nr=nr, nz=nz)
        for nr, nz in ((4, 24), (8, 48), (12, 72), (16, 96), (24, 144))
    }
    cases.update(smooth=replace(c, relief_m=0), zero=replace(c, pressure_pa=0))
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
        a, b = results["grid_16_96"][key], results["grid_24_144"][key]
        change = abs(a - b) / max(abs(b), 1e-20)
        gates[key] = {"relative_change": change, "threshold": 0.05, "passed": change <= 0.05}
    d = {"resolutions": results, "sensitivity": gates, "scope": LIMITATIONS}
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
