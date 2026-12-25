"""Native civil pump meridional RT0 flow and pressure-inception screening LPM."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.pump_meridional import (
    LIMITATIONS,
    PumpMeridionalConfig,
    audit,
    solve,
)

CASE_NAME = "civil_pump_meridional_npsh"
FIELDS = {
    "pressure_abs_pa": "Pa",
    "vapor_margin_pa": "Pa",
    "axial_velocity_m_s": "m/s",
    "radial_velocity_m_s": "m/s",
    "prescribed_swirl_m_s": "m/s",
}


def config_for(g, o):
    return PumpMeridionalConfig(**g, **o, axial_cells=36, cross_cells=8)


def revolved_geometry(nodes, grid, nphi=8):
    """Revolved actual meridional wall and boundary rings, no fictitious blade geometry."""
    contours = [grid[:, 0], grid[:, -1], grid[0, :], grid[-1, :]]
    points = []
    normals = []
    faces = []
    group = []
    theta = np.arange(nphi) * 2 * np.pi / nphi
    for k, contour in enumerate(contours):
        zr = nodes[contour]
        tangent = np.gradient(zr, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        z, r = zr.T
        # Wall normals for inner/outer, end surfaces for inlet/outlet.
        nz = -tangent[:, 1]
        nr = tangent[:, 0]
        if k in (0, 3):
            nz = -nz
            nr = -nr
        p = np.stack(
            (
                np.broadcast_to(z[:, None], (len(z), nphi)),
                r[:, None] * np.cos(theta),
                r[:, None] * np.sin(theta),
            ),
            axis=-1,
        )
        n = np.stack(
            (
                np.broadcast_to(nz[:, None], (len(z), nphi)),
                nr[:, None] * np.cos(theta),
                nr[:, None] * np.sin(theta),
            ),
            axis=-1,
        )
        off = sum(len(x) for x in points)
        points.append(p.reshape(-1, 3))
        normals.append(n.reshape(-1, 3))
        group.extend([k] * (p.size // 3))
        for i in range(len(z) - 1):
            for j in range(nphi):
                nxt = (j + 1) % nphi
                ij = off + i * nphi + j
                ik = off + i * nphi + nxt
                jj = off + (i + 1) * nphi + j
                jk = off + (i + 1) * nphi + nxt
                faces.extend(((ij, ik, jk), (ij, jk, jj)))
    return (
        np.concatenate(points),
        np.concatenate(normals),
        np.asarray(faces, int),
        np.asarray(group, int),
    )


def targets(r):
    v = r["meridional_velocity_m_s"]
    return np.column_stack(
        (r["pressure_abs_pa"], r["pressure_margin_pa"], v[:, 0], v[:, 1], r["swirl_m_s"])
    )


def simulate_native(g, o, folder, *, config=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = config_for(g, o) if config is None else config
    r = solve(c)
    d = audit(c, r)
    p, n, tri, groups = revolved_geometry(r["nodes_zr_m"], r["grid"])
    zr = r["centres_zr_m"]
    q = np.column_stack((zr, np.zeros(len(zr))))
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        vertices_m=p,
        surface_triangles=tri,
        groups=groups,
        meridional_nodes_zr_m=r["nodes_zr_m"],
        meridional_triangles=r["triangles"],
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle mixed RT0 axisymmetric meridional potential finite elements plus explicitly prescribed swirl/Euler energy screen",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": LIMITATIONS,
                "native_query": "Meridional triangle-centre quantities at one azimuth; axisymmetric not blade-resolved 3-D CFD.",
                "pressure_semantics": "Absolute single-phase Bernoulli/rothalpy screen with prescribed swirl and losses. No cavitation volume, measured head or NPSH3.",
                "production_approved": False,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    if not d["single_phase_screen_valid"]:
        # Preserve invalid hypothesis separately; never produce native LPM targets.
        np.savez_compressed(folder / "rejected_pressure_screen.npz", **r)
        raise ValueError(
            "Vapor-pressure onset screen invalidates single-phase labels; no cavitating field generated"
        )
    y = targets(r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    return p, n, q, y


def audit_native(path, g, o, q, target, *, config=None):
    c = config_for(g, o) if config is None else config
    with np.load(path, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files if k not in ("target", "query_m")}
        expected = targets(r)
        zr = r["centres_zr_m"]
        qp = np.column_stack((zr, np.zeros(len(zr))))
        if (
            not np.allclose(q, qp, rtol=1e-6, atol=1e-8)
            or not np.array_equal(a["query_m"], qp)
            or not np.allclose(target, expected, rtol=1e-6, atol=1e-6)
            or not np.array_equal(a["target"], expected)
        ):
            raise ValueError("Native pump targets or geometry mismatch")
        d = audit(c, r)
    if not d["single_phase_screen_valid"]:
        raise ValueError("Unsupported vapor-threshold native labels")
    return d


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil centrifugal pump meridional eye and radial passage",
        domain="civil water pumping and process utilities",
        fields=FIELDS,
        field_scale=(1e5, 1e5, 3.0, 3.0, 25.0),
        characteristic_length_m=0.2,
        tolerance=0.15,
        geometry_params={
            "eye_radius_m": (0.049, 0.057),
            "eye_half_width_m": (0.021, 0.026),
            "outlet_radius_m": (0.15, 0.18),
            "outlet_half_width_m": (0.010, 0.013),
            "inlet_length_m": (0.09, 0.12),
            "bend_radius_m": (0.058, 0.068),
        },
        operating_params={
            "flow_m3_s": (0.016, 0.028),
            "omega_rad_s": (135.0, 175.0),
            "swirl_fraction": (0.60, 0.76),
            "water_temp_c": (24.0, 42.0),
            "altitude_m": (100.0, 900.0),
            "suction_lift_m": (1.0, 3.5),
            "suction_minor_k": (1.5, 3.0),
            "internal_loss_k": (0.5, 1.2),
        },
        reference={
            "name": "Conservative mixed RT0 meridional flow with explicit pressure-inception screen",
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


def straight_reference(c, r):
    """Independent annular straight potential flow: u=Q/A, radial u=0."""
    if not c.straight_only:
        raise ValueError("Straight annular analytical limit required")
    A = np.pi * (
        (c.eye_radius_m + c.eye_half_width_m) ** 2 - (c.eye_radius_m - c.eye_half_width_m) ** 2
    )
    speed = c.flow_m3_s / A
    V = r["meridional_velocity_m_s"]
    center = r["centres_zr_m"]
    weights = 2 * np.pi * center[:, 1] * r["area_m2"]
    ref = np.zeros_like(V)
    ref[:, 0] = speed
    relative = float(
        np.sqrt(np.sum(weights[:, None] * (V - ref) ** 2) / (weights.sum() * speed**2))
    )
    p_exact = r["atmospheric_pa"] - r["rho_kg_m3"] * (
        9.80665 * (c.suction_lift_m + center[:, 0] + r["upstream_loss_m"]) + 0.5 * speed**2
    )
    error = float(np.sqrt(np.average((r["pressure_abs_pa"] - p_exact) ** 2, weights=weights)))
    return {
        "analytic_uniform_axial_speed_m_s": float(speed),
        "relative_velocity_l2": relative,
        "analytic_pressure_rmse_pa": error,
    }


def run_convergence(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = PumpMeridionalConfig()
    configs = {}
    for n, m, label in ((24, 6, "coarse"), (48, 12, "medium"), (96, 24, "fine")):
        configs[f"passage_{label}"] = replace(c, axial_cells=n, cross_cells=m)
        configs[f"straight_{label}"] = replace(
            c,
            axial_cells=n,
            cross_cells=m,
            straight_only=True,
            omega_rad_s=0.0,
            internal_loss_k=0.0,
        )
    out = {}
    for label, conf in configs.items():
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        d = audit_native(folder / label / "native_fields.npz", {}, {}, q, y, config=conf)
        if conf.straight_only:
            with np.load(folder / label / "native_fields.npz", allow_pickle=False) as r:
                d.update(straight_reference(conf, r))
        out[label] = {"axial_cells": conf.axial_cells, "cross_cells": conf.cross_cells, **d}
        (folder / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    return out
