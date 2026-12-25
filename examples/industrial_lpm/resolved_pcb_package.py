"""LPM adapter for explicitly resolved two-package civilian power PCB."""

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.resolved_pcb_package import (
    LIMITATIONS,
    ResolvedPCBConfig,
    audit,
    expected_query,
    flux_replay,
    mesh,
    setup,
    solve,
)

CASE_NAME = "civil_resolved_pcb_junction"
FIELDS = {
    "temperature_k": "K",
    "temperature_rise_k": "K",
    "heat_flux_x_w_m2": "W/m2",
    "heat_flux_y_w_m2": "W/m2",
    "heat_flux_z_w_m2": "W/m2",
}


def config_for(g, o):
    return ResolvedPCBConfig(**g, **o)


def geometry(c):
    """Boundary faces of each actual exterior solid cell; bounded LPM context.

    Package and board geometry is known before solving. Include material
    surfaces and pad/via volume in native arrays; no temperature-derived inputs.
    Surface sample points use the fixed initial geometry, not hot spots.
    """
    edges, mat, _, _ = mesh(c)
    active = mat > 0
    points = []
    normals = []
    tri = []
    groups = []
    for axis in range(3):
        other = [i for i in range(3) if i != axis]
        for side in (-1, 1):
            neighbour = np.zeros_like(active)
            sl = [slice(None)] * 3
            sr = [slice(None)] * 3
            sl[axis] = slice(0, -1)
            sr[axis] = slice(1, None)
            sl = tuple(sl)
            sr = tuple(sr)
            if side > 0:
                neighbour[sl] = active[sr]
            else:
                neighbour[sr] = active[sl]
            cells = np.argwhere(active & ~neighbour)
            for idx in cells:
                v = np.zeros((4, 3))
                v[:, axis] = edges[axis][idx[axis] + (side > 0)]
                a, b = other
                v[:, a] = edges[a][idx[a] + np.array([0, 1, 1, 0])]
                v[:, b] = edges[b][idx[b] + np.array([0, 0, 1, 1])]
                n = np.zeros(3)
                n[axis] = side
                if np.dot(np.cross(v[1] - v[0], v[2] - v[0]), n) < 0:
                    v = v[[0, 3, 2, 1]]
                off = len(points)
                points.extend(v)
                normals.extend([n] * 4)
                groups.extend([mat[tuple(idx)]] * 4)
                tri.extend([[off, off + 1, off + 2], [off, off + 2, off + 3]])
    return np.array(points), np.array(normals), np.array(tri), np.array(groups)


def targets(c, r):
    q = expected_query(r)
    t = r["temperature_k"]
    y = np.column_stack((t, t - c.ambient_k, r["heat_flux_w_m2"]))
    return q, y


def simulate_native(g, o, folder, *, config=None):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    diag = audit(c, r)
    vertices, vertex_normals, tri, groups = geometry(c)
    # One deterministic face-centre per sampled surface cell, solely initial geometry.
    face_centres = vertices.reshape(-1, 4, 3).mean(axis=1)
    face_normals = vertex_normals[::4]
    selection = np.linspace(0, len(face_centres) - 1, min(768, len(face_centres)), dtype=int)
    p, n = face_centres[selection], face_normals[selection]
    q, y = targets(c, r)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        vertices_m=vertices,
        surface_triangles=tri,
        material_regions=groups,
    )
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle 3D anisotropic orthogonal finite-volume conduction and explicit contact/Robin film resistance",
                "scope": LIMITATIONS,
                "configuration": asdict(c),
                "diagnostics": diag,
                "thermal_resistance_semantics": "Mean junction rise divided by each own power at two simultaneous heat sources; apparent, not an isolated Rja.",
                "query_semantics": "All initial active solid FV cell centers; heat flux oriented arithmetic mean of native signed face fluxes, not direct PDE nodal gradient.",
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
        q2, y = targets(c, r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-9)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-6)
        ):
            raise ValueError("Native PCB label/query mismatch")
        return audit(c, r)


def predicted_ledger(c, q, T, flux):
    edges, mat, die, heat, op = setup(c)
    _, _, ids, intf, bnd = op
    initial = expected_query(
        dict(x_edges_m=edges[0], y_edges_m=edges[1], z_edges_m=edges[2], material=mat)
    )
    if not np.allclose(q, initial, rtol=1e-6, atol=1e-9):
        raise ValueError("Predicted PCB query mismatch")
    residual, physical_flux, loss, _ = flux_replay(
        np.asarray(T), heat[mat > 0], c.ambient_k, intf, bnd
    )
    total = c.power_left_w + c.power_right_w
    return {
        "energy_relative": abs(float(loss.sum()) - total) / total,
        "local_residual_normalized": float(np.max(abs(residual))) / total,
        "flux_consistency_relative": float(
            np.linalg.norm(flux - physical_flux) / max(np.linalg.norm(physical_flux), 1e-30)
        ),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil resolved power PCB and dual package junctions",
        domain="civil power electronics thermal management",
        fields=FIELDS,
        field_scale=(350.0, 50.0, 2e4, 2e4, 1e5),
        characteristic_length_m=0.08,
        tolerance=0.15,
        geometry_params={
            "board_width_m": (0.072, 0.088),
            "board_depth_m": (0.045, 0.055),
            "board_thickness_m": (0.0014, 0.0018),
            "copper_thickness_m": (0.000028, 0.000045),
            "package_width_m": (0.011, 0.013),
            "package_depth_m": (0.009, 0.011),
            "die_width_m": (0.0045, 0.0055),
            "via_diameter_m": (0.0004, 0.0006),
            "package_spacing_fraction": (0.32, 0.40),
        },
        operating_params={
            "power_left_w": (1.5, 2.5),
            "power_right_w": (1.0, 2.0),
            "ambient_k": (295.0, 305.0),
            "h_top_w_m2_k": (10.0, 16.0),
            "h_bottom_w_m2_k": (6.0, 12.0),
            "solder_contact_m2_k_w": (1e-6, 4e-6),
            "die_contact_m2_k_w": (3e-6, 8e-6),
        },
        reference={
            "name": "Explicit package/die/FV board reference",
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
