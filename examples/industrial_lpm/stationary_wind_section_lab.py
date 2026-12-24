"""Fixed civilian wind-energy S809 low-Re stationary numerical laboratory LPM."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.stationary_wind_section_lab import (
    LIMITATIONS,
    SOURCE,
    StationarySectionConfig,
    audit,
    couette_limit,
    solve,
)

CASE_NAME = "civil_stationary_s809_low_re"
FIELDS = {
    "velocity_x_m_s": "m/s",
    "velocity_y_m_s": "m/s",
    "speed_m_s": "m/s",
    "pressure_gauge_pa": "Pa",
}


def config_for(g, o):
    return StationarySectionConfig(**g, **o)


def geometry(c, r):
    pts = r["points_chord"] * c.chord_m
    body_ids = r["body_node_ids"]
    outer_ids = r["outer_node_ids"]
    # Actual specimen and enclosing circular boundary, not wing span or moving rotor.
    p = []
    norm = []
    groups = []
    for j, loop in enumerate((pts[body_ids], pts[outer_ids])):
        tangent = np.roll(loop, -1, axis=0) - np.roll(loop, 1, axis=0)
        v = np.column_stack((tangent[:, 1], -tangent[:, 0]))
        v /= np.linalg.norm(v, axis=1)[:, None]
        if j == 0:
            v = -v  # clockwise specimen: outward solid normal
        p.append(np.column_stack((loop, np.zeros(len(loop)))))
        norm.append(np.column_stack((v, np.zeros(len(loop)))))
        groups.extend([j] * len(loop))
    return np.concatenate(p), np.concatenate(norm), np.asarray(groups)


def targets(c, r):
    pts = r["points_chord"]
    tri = r["triangles"]
    body_ids = r["body_node_ids"]
    na = len(body_ids)
    # Deterministic all-or-uniformly-spaced native centroid subset and all native specimen vertices.
    idx = np.unique(np.linspace(0, len(tri) - 1, min(1200, len(tri)), dtype=int))
    cent = pts[tri[idx]].mean(axis=1)
    speed = c.reynolds * c.kinematic_viscosity_m2_s / c.chord_m
    rho = c.density_kg_m3
    vel = r["velocity_centres_dimensionless"][idx] * speed
    pp = r["pressure_centres_dimensionless"][idx] * rho * speed**2
    # Pressure gauge offset from area-weighted raw P1 cell pressure, as in native solver.
    a, b, d = pts[tri].transpose(1, 0, 2)
    area = (
        np.abs(
            (b[:, 0] - a[:, 0]) * (d[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (d[:, 0] - a[:, 0])
        )
        / 2
    )
    raw = r["pressure_dofs"]
    mean = np.average(raw[tri].mean(axis=1), weights=area)
    wallp = (raw[body_ids] - mean) * rho * speed**2
    xy = np.vstack((cent, pts[body_ids])) * c.chord_m
    q = np.column_stack((xy, np.zeros(len(xy))))
    vel = np.vstack((vel, np.zeros((na, 2))))
    y = np.column_stack((vel, np.linalg.norm(vel, axis=1), np.r_[pp, wallp]))
    wall = np.r_[np.zeros(len(idx), bool), np.ones(na, bool)]
    return q, y, idx, wall


def simulate_native(g, o, folder, *, config=None):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    p, n, groups = geometry(c, r)
    q, y, idx, wall = targets(c, r)
    np.savez_compressed(
        folder / "native_fields.npz",
        **r,
        query_m=q,
        target=y,
        query_triangle_index=idx,
        wall_query_mask=wall,
    )
    xyz = np.column_stack((r["points_chord"] * c.chord_m, np.zeros(len(r["points_chord"]))))
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        groups=groups,
        vertices_m=xyz,
        surface_triangles=r["triangles"],
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle native Taylor-Hood P2/P1 steady low-Re laboratory flow",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": LIMITATIONS,
                "source_geometry": SOURCE,
                "production_approved": False,
                "representation": "Fixed public wind-energy S809 specimen and chamber, full native FEM DOFs and mesh; <=1200 native triangle-centres plus all specimen wall vertices, sample-weighted metrics. Not RANS or experimental data.",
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
        r = {
            k: a[k]
            for k in a.files
            if k not in ("target", "query_m", "query_triangle_index", "wall_query_mask")
        }
        q2, y, idx, wall = targets(c, r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.array_equal(a["query_triangle_index"], idx)
            or not np.array_equal(a["wall_query_mask"], wall)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-6)
        ):
            raise ValueError("native stationary section data mismatch")
        return audit(c, r)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil stationary NREL S809 numerical viscous laboratory",
        domain="civil wind energy laboratory specimen",
        fields=FIELDS,
        field_scale=(0.1, 0.1, 0.1, 10.0),
        characteristic_length_m=0.3,
        tolerance=0.10,
        geometry_params={"chord_m": (0.04, 0.08), "chamber_radius_chords": (4.0, 6.0)},
        operating_params={
            "reynolds": (1.0, 3.0),
            "kinematic_viscosity_m2_s": (0.001, 0.002),
            "density_kg_m3": (950.0, 1050.0),
        },
        reference={
            "name": "Native stationary body-fitted low-Re mixed FEM and analytical Couette limit",
            "implements": "solver",
            "provenance": LIMITATIONS + " " + SOURCE,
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
    c = StationarySectionConfig()
    configs = {
        label: replace(c, angular_refinement=n, radial_cells=8 * n)
        for n, label in ((1, "coarse"), (2, "medium"), (4, "fine"))
    }
    configs["wall_grading"] = replace(configs["medium"], radial_grading=4.0)
    results = {}
    for label, conf in configs.items():
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        d = audit_native(folder / label / "native_fields.npz", {}, {}, q, y, config=conf)
        if label in ("coarse", "medium", "fine"):
            n = {"coarse": 1, "medium": 2, "fine": 4}[label]
            d["independent_couette_relative_l2"] = couette_limit(32 * n, 8 * n)
        results[label] = d
        (folder / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    return results
