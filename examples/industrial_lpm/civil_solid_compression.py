"""Native civil solid compression reference and geometry-heldout LPM."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_solid_compression import (
    LIMITATIONS,
    CivilCompressionConfig,
    audit,
    operators,
    recovery,
    solve,
)

CASE_NAME = "civil_axisymmetric_compression_coupon"
FIELDS = {
    "radial_displacement_m": "m",
    "axial_displacement_m": "m",
    "sigma_rr_pa": "Pa",
    "sigma_zz_pa": "Pa",
    "sigma_hoop_pa": "Pa",
    "sigma_rz_pa": "Pa",
}


def config_for(g, o):
    return CivilCompressionConfig(**g, **o)


def geometry(c):
    # Actual revolved cylinder surface (side and planar circular ends).
    phi = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    z = np.linspace(0, c.height_m, c.nz + 1)
    side = np.array(
        [
            np.column_stack(
                [c.radius_m * np.cos(phi), c.radius_m * np.sin(phi), np.full_like(phi, a)]
            )
            for a in z
        ]
    )
    nor = np.column_stack([np.cos(phi), np.sin(phi), np.zeros_like(phi)])
    points = side.reshape(-1, 3)
    normals = np.tile(nor, (len(z), 1))
    tri = []
    for k in range(c.nz):
        for i in range(32):
            j = (i + 1) % 32
            a = k * 32 + i
            b = k * 32 + j
            tri.extend([(a, b, b + 32), (a, b + 32, a + 32)])
    for face, sign in [(0.0, -1), (c.height_m, 1)]:
        start = len(points)
        rad = np.linspace(0, c.radius_m, c.nr + 1)[1:]
        disk = np.array(
            [
                np.column_stack([a * np.cos(phi), a * np.sin(phi), np.full_like(phi, face)])
                for a in rad
            ]
        ).reshape(-1, 3)
        disk = np.vstack([[0, 0, face], disk])
        points = np.vstack([points, disk])
        normals = np.vstack([normals, np.tile([0, 0, sign], (len(disk), 1))])
        for i in range(32):
            j = (i + 1) % 32
            triangles = [(start, start + 1 + i, start + 1 + j)]
            for k in range(len(rad) - 1):
                a = start + 1 + k * 32 + i
                b = start + 1 + k * 32 + j
                triangles.extend([(a, a + 32, b + 32), (a, b + 32, b)])
            tri.extend([t if sign > 0 else t[::-1] for t in triangles])
    return points, normals, np.asarray(tri)


def targets(r):
    rz = r["nodes_rz_m"]
    q = np.column_stack([rz[:, 0], np.zeros(len(rz)), rz[:, 1]])
    return q, np.column_stack([r["displacement_m"], r["nodal_stress_pa"]])


def simulate_native(g, o, folder, *, config=None):
    c = config if config is not None else config_for(g, o)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    p, n, t = geometry(c)
    q, y = targets(r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        vertices_m=p,
        surface_triangles=t,
        groups=np.zeros(len(p), int),
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "Native sparse 3x3-quadrature axisymmetric Q4, 2*pi*r physical weight",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": LIMITATIONS,
                "production_approved": False,
                "query_semantics": "Actual meridian material nodes at Cartesian (r,0,z), radial/axial displacements and recovered stress; not full 3D mesh. Geometry is revolved surface context.",
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    # Fixed representation stride; full cylinder mesh and meridian data retained.
    return p[::3], n[::3], q, y


def audit_native(path, g, o, q, target, *, config=None):
    c = config if config is not None else config_for(g, o)
    with np.load(path, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files if k not in ("query_m", "target")}
        q2, y = targets(r)
        if not np.array_equal(a["query_m"], q2) or not np.array_equal(a["target"], y):
            raise ValueError("native query/target mismatch")
        if not np.allclose(q, q2, rtol=1e-6, atol=1e-9) or not np.allclose(
            target, y, rtol=1e-6, atol=1e-8
        ):
            raise ValueError("native dataset mismatch")
        return audit(c, r)


def prediction_gates(c, q, pred):
    ops = operators(c)
    nodes, e, b, w, pos, k, f, fixed = ops
    if pred.shape != (len(nodes), 6) or not np.allclose(q[:, [0, 2]], nodes, rtol=1e-6, atol=1e-9):
        raise ValueError("complete native meridian query required")
    u = pred[:, :2]
    residual = k @ u.ravel() - f.ravel()
    free = np.setdiff1d(np.arange(len(residual)), fixed)
    fscale = c.pressure_pa * np.pi * c.radius_m**2
    uscale = c.pressure_pa * max(c.radius_m, c.height_m) / c.young_pa
    _, _, sn = recovery(c, ops, u)
    return {
        "constraint_relative": float(np.max(abs(u.ravel()[fixed])) / uscale),
        "weak_equilibrium_relative": float(np.linalg.norm(residual[free]) / fscale),
        "constitutive_relative": float(
            np.linalg.norm(pred[:, 2:] - sn) / (c.pressure_pa * np.sqrt(len(nodes)))
        ),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil solid compression coupon: axisymmetric meridian and hoop strain",
        domain="civil materials laboratory",
        fields=FIELDS,
        field_scale=(1e-5, 2e-5, 1e6, 1e6, 1e6, 1e6),
        characteristic_length_m=0.05,
        tolerance=0.10,
        geometry_params={"radius_m": (0.021, 0.030), "height_m": (0.036, 0.054)},
        operating_params={
            "young_pa": (2.5e9, 3.5e9),
            "poisson": (0.28, 0.36),
            "pressure_pa": (0.7e6, 1.3e6),
            "profile": (0.12, 0.40),
        },
        reference={
            "name": "Native sparse r-weighted Q4 axisymmetric compression",
            "implements": "solver",
            "provenance": LIMITATIONS,
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("unsafe native label")
        x, n, q, y = simulate_native(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        return pp.lpm.case(spec, points=x, normals=n, query=q, target=y)

    return p, simulate


def run_convergence(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = CivilCompressionConfig()
    d = {}
    for family, base in (("nonuniform", c), ("uniform", replace(c, profile=0.0))):
        d[family] = {}
        for label, nr, nz in (("coarse", 6, 8), ("medium", 12, 16), ("fine", 24, 32)):
            conf = replace(base, nr=nr, nz=nz)
            path = folder / (family + "_" + label)
            _, _, q, y = simulate_native({}, {}, path, config=conf)
            d[family][label] = audit_native(path / "native_fields.npz", {}, {}, q, y, config=conf)
    sensitivity = {}
    for k in ("top_mean_compression_m", "peak_nodal_stress_pa", "elastic_energy_j"):
        a, b = [d["nonuniform"][level][k] for level in ("medium", "fine")]
        change = abs(a - b) / max(abs(b), 1e-30)
        sensitivity[k] = {
            "medium_fine_relative": change,
            "threshold": 0.03,
            "passed": bool(change <= 0.03),
        }
    result = {"resolutions": d, "sensitivity": sensitivity, "scope": LIMITATIONS}
    (folder / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
