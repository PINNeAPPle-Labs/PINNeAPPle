"""Native conjugate plate-fin thermal LPM with full 3D cell fields."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.plate_fin_conjugate import (
    LIMITATIONS,
    PlateFinConfig,
    audit,
    fin_limit,
    solve,
)

CASE_NAME = "plate_fin_heatsink_conjugate"
FIELDS = {
    "temperature_k": "K",
    "temperature_rise_k": "K",
    "axial_velocity_m_s": "m/s",
    "channel_pressure_drop_pa": "Pa",
}


def config_for(g, o):
    return PlateFinConfig(**g, **o, nx=10, ny=6, nz_gap=2)


def geometry(c, r):
    # Actual external block surfaces of base and each fin; no fictitious fan or manifold.
    xe, ye, ze = r["x_edges_m"], r["y_edges_m"], r["z_edges_m"]
    blocks = [([0, ye[0], 0], [xe[-1], 0, ze[-1]])]
    for j in range(c.fins):
        low = j * (c.fin_thickness_m + c.gap_m)
        blocks.append(([0, 0, low], [xe[-1], ye[-1], low + c.fin_thickness_m]))
    points = []
    normals = []
    faces = []
    groups = []
    for index, (lo, hi) in enumerate(blocks):
        lo = np.asarray(lo)
        hi = np.asarray(hi)
        for axis in range(3):
            other = [i for i in range(3) if i != axis]
            for side in (0, 1):
                # 3x3 samples on each actual face, exact position and outward normal.
                U, V = np.meshgrid(
                    np.linspace(lo[other[0]], hi[other[0]], 3),
                    np.linspace(lo[other[1]], hi[other[1]], 3),
                    indexing="ij",
                )
                p = np.zeros((9, 3))
                p[:, axis] = [lo, hi][side][axis]
                p[:, other[0]] = U.ravel()
                p[:, other[1]] = V.ravel()
                normal = np.zeros_like(p)
                normal[:, axis] = 2 * side - 1
                off = sum(len(x) for x in points)
                points.append(p)
                normals.append(normal)
                groups.extend([index] * len(p))
                for i in range(2):
                    for j in range(2):
                        a = off + i * 3 + j
                        b = a + 1
                        d = a + 3
                        e = d + 1
                        faces.extend([(a, b, e), (a, e, d)])
    return np.concatenate(points), np.concatenate(normals), np.asarray(faces), np.asarray(groups)


def targets(c, r):
    x, y, z = [(r[k][1:] + r[k][:-1]) / 2 for k in ("x_edges_m", "y_edges_m", "z_edges_m")]
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    q = np.column_stack((X.ravel(), Y.ravel(), Z.ravel()))
    T = r["temperature_k"].ravel()
    dp = float(r["pressure_gradient_pa_m"]) * c.length_m
    y = np.column_stack((T, T - c.air_inlet_k, r["velocity_m_s"].ravel(), np.full(T.size, dp)))
    return q, y


def simulate_native(g, o, folder, *, config=None):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    p, n, tri, grp = geometry(c, r)
    q, y = targets(c, r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        vertices_m=p,
        surface_triangles=tri,
        groups=grp,
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle 3D conjugate steady solid-air FV with numerical rectangular Poisson flow",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": LIMITATIONS,
                "production_approved": False,
                "pressure_label": "Scalar channel pressure loss repeated at every query, not a local pressure field.",
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return p, n, q, y


def audit_native(path, g, o, q, target, *, config=None):
    c = config_for(g, o) if config is None else config
    with np.load(path, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files if k not in ("target", "query_m")}
        q2, y = targets(c, r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-6)
        ):
            raise ValueError("native plate fin fields or geometry mismatch")
        return audit(c, r)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil electronic power module conjugate plate-fin heatsink",
        domain="power electronics thermal design",
        fields=FIELDS,
        field_scale=(350.0, 70.0, 3.0, 30.0),
        characteristic_length_m=0.08,
        tolerance=0.10,
        geometry_params={
            "length_m": (0.075, 0.105),
            "gap_m": (0.004, 0.006),
            "fin_thickness_m": (0.0012, 0.0018),
            "fin_height_m": (0.020, 0.032),
            "base_thickness_m": (0.004, 0.007),
            "heater_m": (0.020, 0.028),
        },
        operating_params={
            "power_w": (15.0, 30.0),
            "air_inlet_k": (293.0, 313.0),
            "mean_velocity_m_s": (1.5, 2.5),
            "metal_k_w_mk": (170.0, 215.0),
            "tim_m2k_w": (5e-6, 2e-5),
            "fin_contact_m2k_w": (0.0, 1e-5),
            "ambient_h_w_m2k": (2.0, 8.0),
        },
        reference={
            "name": "Conservative 3D conjugate FV with explicit flow and thermal ledger",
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
    c = PlateFinConfig()
    results = {}
    for n, label in [(1, "coarse"), (2, "medium"), (4, "fine")]:
        conf = replace(c, nx=8 * n, ny=4 * n, nz_gap=2 * n, nz_fin=n, ny_base=n)
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        d = audit_native(folder / label / "native_fields.npz", {}, {}, q, y, config=conf)
        d["fin_limit_relative_l2"] = fin_limit(
            c.fin_height_m, c.fin_thickness_m, c.metal_k_w_mk, 25.0, 350.0, 303.0, 8 * n
        )
        results[label] = d
        (folder / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    return results
