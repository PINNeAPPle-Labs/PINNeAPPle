"""Native civil extended-period pressure-dependent water district LPM."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.water_district_eps import (
    LIMITATIONS,
    WaterDistrictConfig,
    audit,
    independent_snapshot,
    solve,
)

CASE_NAME = "civil_water_distribution_eps"
FIELDS = {"pressure_head_m": "m", "minimum_pressure_head_m": "m", "delivered_demand_fraction": "1"}


def config_for(g, o):
    return WaterDistrictConfig(**g, **o)


def geometry(r):
    nodes = r["nodes_m"]
    pts = []
    normals = []
    tri = []
    group = []
    angles = np.arange(8) * 2 * np.pi / 8
    for i, ((a, b), d) in enumerate(zip(r["edges"], r["diameter_m"], strict=True)):
        p0, p1 = nodes[a], nodes[b]
        direction = p1 - p0
        direction /= np.linalg.norm(direction)
        v = np.cross(direction, [0, 0, 1.0])
        v /= np.linalg.norm(v)
        w = np.cross(direction, v)
        radial = np.cos(angles)[:, None] * v + np.sin(angles)[:, None] * w
        off = sum(len(x) for x in pts)
        ring = np.stack([p0, p0 + (p1 - p0) * 0.5, p1])[:, None, :] + 0.5 * d * radial[None, :, :]
        pts.append(ring.reshape(-1, 3))
        normals.append(np.tile(radial, (3, 1)))
        group.extend([i] * 24)
        for j in range(2):
            for k in range(8):
                aa = off + j * 8 + k
                bb = off + j * 8 + (k + 1) % 8
                tri.extend([(aa, bb, bb + 8), (aa, bb + 8, aa + 8)])
    return np.concatenate(pts), np.concatenate(normals), np.asarray(tri), np.asarray(group)


def targets(r):
    q = r["nodes_m"][:12]
    pressure = r["head_m"][:, :12] - q[None, :, 2]
    fraction = r["delivered_m3_s"][:, :12].sum(axis=0) / r["requested_m3_s"][:, :12].sum(axis=0)
    y = np.column_stack((pressure[-1], pressure.min(axis=0), fraction))
    return q, y


def simulate_native(g, o, folder, *, config=None):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    p, n, tri, grp = geometry(r)
    q, y = targets(r)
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
                "solver": "PINNeAPPle extended-period hydraulic graph, prescribed Darcy resistance and pressure-dependent demand with implicit storage",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": LIMITATIONS,
                "production_approved": False,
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
        q2, y = targets(r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-6)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-6)
        ):
            raise ValueError("native water district geometry or field mismatch")
        return audit(c, r)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil looped water district with tank and dual supplies",
        domain="civil water utilities",
        fields=FIELDS,
        field_scale=(45.0, 45.0, 1.0),
        characteristic_length_m=1200.0,
        tolerance=0.10,
        geometry_params={
            "spacing_x_m": (280.0, 420.0),
            "spacing_y_m": (220.0, 360.0),
            "elevation_span_m": (5.0, 12.0),
            "trunk_diameter_m": (0.21, 0.28),
            "lateral_diameter_m": (0.14, 0.20),
            "tank_area_m2": (500.0, 850.0),
        },
        operating_params={
            "friction_factor": (0.018, 0.030),
            "demand_factor": (0.85, 1.15),
            "primary_head_m": (36.0, 41.0),
            "backup_head_m": (50.0, 56.0),
            "pump_shutoff_head_m": (25.0, 31.0),
            "pump_curve_s2_m5": (4200.0, 5200.0),
            "initial_tank_head_m": (52.0, 57.0),
            "service_head_m": (23.0, 28.0),
            "valve_extra_k": (3.0, 9.0),
        },
        reference={
            "name": "Civil pressure-driven quasi-steady graph and tank-volume/energy replay",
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
    c = WaterDistrictConfig()
    configs = {f"time_{n}": replace(c, steps=n) for n in (48, 96, 192)}
    configs.update({f"graph_{n}": replace(c, steps=48, subdivisions=n) for n in (1, 2, 4)})
    results = {}
    for label, conf in configs.items():
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        d = audit_native(folder / label / "native_fields.npz", {}, {}, q, y, config=conf)
        # Independent flow-cycle nullspace at selected states, including pump outage.
        if label == "time_96":
            with np.load(folder / label / "native_fields.npz", allow_pickle=False) as a:
                d["independent_snapshots"] = {
                    str(i): independent_snapshot(conf, a, i) for i in (0, 42, 95)
                }
        results[label] = d
        (folder / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    return results
