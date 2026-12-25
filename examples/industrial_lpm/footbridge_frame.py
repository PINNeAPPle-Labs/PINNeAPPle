"""Native civil steel footbridge elastic frame LPM."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.footbridge_frame import (
    LIMITATIONS,
    FootbridgeConfig,
    audit,
    beam_limit,
    solve,
)

CASE_NAME = "steel_footbridge_frame"
FIELDS = {
    "downward_deflection_m": "m",
    "vertical_mode_amplitude": "1",
    "vertical_frequency_hz": "Hz",
}


def config_for(g, o):
    return FootbridgeConfig(**g, **o)


def geometry(c, r):
    # Swept I-section side surfaces at real girder and crossbeam centre-lines.
    n = r["nodes_m"]
    e = r["elements"]
    groups = r["group"]
    points = []
    normals = []
    faces = []
    tags = []
    m = c.bays * c.elements_per_bay
    members = [(n[0], n[m], 0), (n[m + 1], n[2 * m + 1], 0)]
    members.extend((n[a], n[b], 1) for a, b in e[groups == 1])
    for idx, (a, b, g) in enumerate(members):
        h, w, tf, tw = (
            [
                c.girder_height_m,
                c.girder_flange_width_m,
                c.girder_flange_thickness_m,
                c.girder_web_thickness_m,
            ]
            if g == 0
            else [
                c.cross_height_m,
                c.cross_flange_width_m,
                c.cross_flange_thickness_m,
                c.cross_web_thickness_m,
            ]
        )
        outline = np.asarray(
            [
                [-w / 2, -h / 2],
                [w / 2, -h / 2],
                [w / 2, -h / 2 + tf],
                [tw / 2, -h / 2 + tf],
                [tw / 2, h / 2 - tf],
                [w / 2, h / 2 - tf],
                [w / 2, h / 2],
                [-w / 2, h / 2],
                [-w / 2, h / 2 - tf],
                [-tw / 2, h / 2 - tf],
                [-tw / 2, -h / 2 + tf],
                [-w / 2, -h / 2 + tf],
            ]
        )
        tangent = b - a
        tangent /= np.linalg.norm(tangent)
        ez = np.array([0.0, 0.0, 1.0])
        ey = np.cross(ez, tangent)
        center = np.linspace(a, b, 9 if g == 0 else 3)
        for j in range(len(outline)):
            p0, p1 = outline[j], outline[(j + 1) % len(outline)]
            edge = p1 - p0
            local_normal = np.array([edge[1], -edge[0]]) / np.linalg.norm(edge)
            normal = local_normal[0] * ey + local_normal[1] * ez
            corners = np.stack(
                [center + p0[0] * ey + p0[1] * ez, center + p1[0] * ey + p1[1] * ez], axis=1
            )
            off = sum(len(x) for x in points)
            p = corners.reshape(-1, 3)
            points.append(p)
            normals.append(np.tile(normal, (len(p), 1)))
            tags.extend([idx] * len(p))
            for k in range(len(center) - 1):
                aa = off + 2 * k
                bb = aa + 1
                dd = aa + 2
                ee = aa + 3
                faces.extend([(aa, bb, ee), (aa, ee, dd)])
    # Deck surface is nonstructural mass/load representation, not a meshed composite slab.
    z = c.girder_height_m / 2
    X, Y = np.meshgrid(
        np.linspace(0, c.span_m, 13),
        np.linspace(-c.deck_width_m / 2, c.deck_width_m / 2, 5),
        indexing="ij",
    )
    p = np.column_stack((X.ravel(), Y.ravel(), np.full(X.size, z)))
    off = sum(len(a) for a in points)
    points.append(p)
    normals.append(np.tile([0.0, 0.0, 1.0], (len(p), 1)))
    tags.extend([len(members)] * len(p))
    for j in range(12):
        for k in range(4):
            a = off + j * 5 + k
            b = a + 1
            d = a + 5
            e = d + 1
            faces.extend([(a, b, e), (a, e, d)])
    return np.concatenate(points), np.concatenate(normals), np.asarray(faces), np.asarray(tags)


def targets(r):
    n = r["nodes_m"]
    iz = int(r["vertical_mode_index"])
    z = np.abs(r["mode_shapes"][:, 2, iz])
    z = z / z.max()
    hz = np.sqrt(r["eigenvalue_rad2_s2"][iz]) / (2 * np.pi)
    y = np.column_stack((-r["displacement"][:, 2], z, np.full(len(n), hz)))
    return n, y


def simulate_native(g, o, folder, *, config=None):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    p, n, tri, grp = geometry(c, r)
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
                "solver": "PINNeAPPle 3D linear frame FE with consistent mass and modal solve",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": LIMITATIONS,
                "production_approved": False,
                "query_semantics": "Frame centreline nodes, mode magnitude phase-invariant normalized by peak, frequency scalar repeated. Deck surface is load/mass envelope only.",
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    # Predeclared stride for geometry context; archive all I-profile and deck surfaces separately.
    return p[::3], n[::3], q, y


def audit_native(path, g, o, q, target, *, config=None):
    c = config_for(g, o) if config is None else config
    with np.load(path, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files if k not in ("target", "query_m")}
        q2, y = targets(r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-7)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-6)
        ):
            raise ValueError("native footbridge fields or query mismatch")
        return audit(c, r)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil steel pedestrian bridge twin-girder frame",
        domain="civil footbridge elasticity",
        fields=FIELDS,
        field_scale=(0.1, 1.0, 5.0),
        characteristic_length_m=24.0,
        tolerance=0.10,
        geometry_params={
            "span_m": (18.0, 28.0),
            "deck_width_m": (2.4, 2.9),
            "girder_spacing_m": (1.7, 2.1),
            "girder_height_m": (0.75, 1.05),
            "girder_flange_width_m": (0.25, 0.34),
            "girder_flange_thickness_m": (0.018, 0.026),
            "girder_web_thickness_m": (0.010, 0.015),
            "cross_height_m": (0.28, 0.37),
        },
        operating_params={
            "deck_mass_kg_m2": (200.0, 270.0),
            "pedestrian_pressure_pa": (1000.0, 2200.0),
            "load_imbalance": (0.02, 0.15),
            "young_pa": (195e9, 215e9),
            "density_kg_m3": (7750.0, 7900.0),
        },
        reference={
            "name": "Native 3D Euler-Bernoulli frame, independent static/modal equilibrium and analytic beam",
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
    results = {}
    c = FootbridgeConfig()
    for n, label in [(1, "coarse"), (2, "medium"), (4, "fine")]:
        conf = replace(c, elements_per_bay=n)
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        d = audit_native(folder / label / "native_fields.npz", {}, {}, q, y, config=conf)
        d["independent_simple_beam"] = beam_limit(4 * n)
        results[label] = d
        (folder / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    return results
