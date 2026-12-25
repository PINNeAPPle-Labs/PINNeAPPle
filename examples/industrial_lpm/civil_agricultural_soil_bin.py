"""Civil agricultural soil-bin contact fields, true initial wheel geometry and LPM."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_agricultural_soil_bin import (
    LIMITATIONS,
    SoilBinConfig,
    audit,
    contact,
    solve,
)

CASE_NAME = "civil_agricultural_soil_bin"
FIELDS = {
    "pressure_pa": "Pa",
    "shear_pa": "Pa",
    "horizontal_reaction_n": "N",
    "vertical_reaction_n": "N",
    "moment_nm": "N m",
    "shear_power_w": "W",
    "normal_traction_power_w": "W",
}


def config_for(g, o):
    return SoilBinConfig(**g, **o)


def geometry(c):
    # Initial smooth cylinder only; actual prescribed sinkage is an operating
    # input and contact query coordinates are known from it, not an inferred label.
    na = 64
    nw = 8
    angle = np.linspace(0, 2 * np.pi, na, endpoint=False)
    yy = np.linspace(-c.width_m / 2, c.width_m / 2, nw + 1)
    t, y = np.meshgrid(angle, yy, indexing="ij")
    xyz = np.stack((c.radius_m * np.sin(t), y, c.radius_m * (1 - np.cos(t))), axis=-1).reshape(
        -1, 3
    )
    normals = np.stack((np.sin(t), np.zeros_like(t), -np.cos(t)), axis=-1).reshape(-1, 3)
    tri = []
    for i in range(na):
        j = (i + 1) % na
        for k in range(nw):
            a = i * (nw + 1) + k
            b = j * (nw + 1) + k
            tri.extend([(a, b, b + 1), (a, b + 1, a + 1)])
    # Add closed planar end caps as distinct surface vertices/normals.
    vertices = list(xyz)
    norms = list(normals)
    groups = [0] * len(vertices)
    for side, sign in ((0, -1), (nw, 1)):
        base = len(vertices)
        vertices.append([0.0, yy[side], c.radius_m])
        norms.append([0.0, sign, 0.0])
        groups.append(1)
        for i in range(na):
            vertices.append(xyz[i * (nw + 1) + side])
            norms.append([0.0, sign, 0.0])
            groups.append(1)
        for i in range(na):
            a = base + 1 + i
            b = base + 1 + (i + 1) % na
            tri.append((base, a, b) if sign > 0 else (base, b, a))
    verts = np.asarray(vertices)
    nn = np.asarray(norms)
    triangles = np.asarray(tri)
    # Reorient any triangle to its recorded outward normal.
    normal = np.cross(
        verts[triangles[:, 1]] - verts[triangles[:, 0]],
        verts[triangles[:, 2]] - verts[triangles[:, 0]],
    )
    ref = nn[triangles].mean(axis=1)
    bad = np.einsum("ij,ij->i", normal, ref) < 0
    triangles[bad] = triangles[bad][:, [0, 2, 1]]
    return verts, nn, np.asarray(groups), triangles


def target_fields(c, r):
    q = r["coordinates_m"].reshape(-1, 3)
    globals_ = np.broadcast_to(r["global"], (len(q), 5))
    return q, np.column_stack((r["pressure_pa"].ravel(), r["shear_pa"].ravel(), globals_))


def simulate_native(g, o, folder, *, config=None):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    if (
        max(
            d[k]
            for k in (
                "power_relative",
                "constitutive_relative",
                "shear_displacement_replay_m",
                "tangential_velocity_replay_m_s",
                "local_replay_relative",
                "global_replay_relative",
                "pressure_negativity_pa",
                "shear_cap_violation_pa",
                "negative_shear_power_w",
            )
        )
        > 1e-8
    ):
        raise ValueError("Native contact law/work verification failed")
    if max(d["adaptive_force_scaled_l2"], d["front_normal_analytic_relative"]) > 0.02:
        raise ValueError("Native independent angular quadrature discrepancy")
    x, n, groups, t = geometry(c)
    actual = x.copy()
    actual[:, 2] -= c.radius_m * c.sinkage_fraction
    q, y = target_fields(c, r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=x,
        normals=n,
        groups=groups,
        vertices_m=x,
        surface_triangles=t,
        actual_prescribed_sinkage_vertices_m=actual,
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle Bekker-Wong resolved midpoint contact quadrature",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": LIMITATIONS,
                "production_approved": False,
                "representation": "Initial smooth closed wheel surface, actual prescribed sunk geometry separately, native contact arc-by-width quadrature and dimensional force/pressure/power. Soil not resolved in 3D; contact geometry conditional only on known sinkage/slip.",
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return x, n, q, y


def audit_native(path, g, o, q, target, *, config=None):
    c = config_for(g, o) if config is None else config
    with np.load(path, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files if k not in ("query_m", "target")}
        q2, y = target_fields(c, r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-6)
        ):
            raise ValueError("Native contact archive/dataset mismatch")
        return audit(c, r)


def predicted_ledger(c, predicted):
    tf, tm, tr, t, y, area, front = contact(c)
    if predicted.shape != (t.size, 7):
        raise ValueError("Prediction must cover actual declared contact quadrature")
    p = predicted[:, 0].reshape(t.shape)
    tau = predicted[:, 1].reshape(t.shape)
    cap = c.cohesion_pa + p * np.tan(np.radians(c.friction_deg))
    v = c.radius_m * c.rotation_rad_s * (1 - c.slip)
    vel = c.radius_m * c.rotation_rad_s - v * np.cos(t)
    forces = np.array(
        [
            np.sum((tau * np.cos(t) - p * np.sin(t)) * area),
            np.sum((p * np.cos(t) + tau * np.sin(t)) * area),
            np.sum(c.radius_m * tau * area),
            np.sum(tau * vel * area),
            np.sum(p * v * np.sin(t) * area),
        ]
    )
    glob = predicted[:, 2:]
    means = glob.mean(axis=0)
    ps = (
        c.cohesion_modulus_n_m2 / c.width_m + c.friction_modulus_n_m3
    ) * c.radius_m * c.sinkage_fraction + c.cohesion_pa
    fs = ps * area.sum()
    scale = fs * np.array(
        [1.0, 1.0, c.radius_m, c.radius_m * c.rotation_rad_s, c.radius_m * c.rotation_rad_s]
    )
    normalized = np.abs(forces - means) / scale
    # Independently check signed shaft/translation work from raw predicted scalars.
    balance = abs(means[2] * c.rotation_rad_s - means[0] * v - means[3] - means[4]) / (
        fs * c.radius_m * c.rotation_rad_s
    )
    return {
        "pressure_negativity_relative": float(max(0.0, -p.min()) / ps),
        "shear_cap_violation_relative": float(max(0.0, np.max(abs(tau) - cap)) / ps),
        "negative_shear_work_relative": float(
            max(0.0, -np.min(tau * vel)) / (ps * c.radius_m * c.rotation_rad_s)
        ),
        "resultant_replay_relative": float(np.max(normalized)),
        "resultant_constancy_relative": float(np.max(np.ptp(glob, axis=0) / scale)),
        "shaft_work_relative": float(balance),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil agricultural smooth-wheel soil-bin contact",
        domain="civil agricultural laboratory soil contact",
        fields=FIELDS,
        field_scale=(10000.0, 5000.0, 100.0, 250.0, 30.0, 10.0, 10.0),
        characteristic_length_m=0.3,
        tolerance=0.1,
        geometry_params={"radius_m": (0.23, 0.32), "width_m": (0.12, 0.19)},
        operating_params={
            "sinkage_fraction": (0.055, 0.13),
            "slip": (0.05, 0.20),
            "rotation_rad_s": (0.55, 0.85),
            "cohesion_pa": (800.0, 1400.0),
            "friction_deg": (23.0, 32.0),
            "shear_length_m": (0.020, 0.035),
            "cohesion_modulus_n_m2": (1000.0, 1500.0),
            "friction_modulus_n_m3": (200000.0, 300000.0),
        },
        reference={
            "name": "Resolved Bekker-Wong midpoint contact quadrature and independent existing adaptive/analytic front pressure integral",
            "implements": "solver",
            "provenance": LIMITATIONS,
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("Unsafe native case label")
        x, n, q, y = simulate_native(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        return pp.lpm.case(spec, points=x, normals=n, query=q, target=y)

    return p, simulate


def run_convergence(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = SoilBinConfig()
    results = {}
    for label, n in (("coarse", 10), ("medium", 20), ("fine", 40), ("width", 40)):
        conf = replace(c, n_angle=n, n_width=10 if label == "width" else 5)
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        results[label] = audit_native(
            folder / label / "native_fields.npz", {}, {}, q, y, config=conf
        )
    gates = {}
    for key in (
        "horizontal_reaction_n",
        "vertical_reaction_n",
        "moment_nm",
        "shear_power_w",
        "normal_traction_power_w",
    ):
        a, b = results["medium"][key], results["fine"][key]
        rel = abs(a - b) / max(abs(b), 1e-12)
        width = abs(results["width"][key] - b) / max(abs(b), 1e-12)
        gates[key] = {
            "relative_change": rel,
            "threshold": 0.02,
            "passed": rel <= 0.02,
            "width_relative": width,
            "width_passed": width <= 1e-10,
        }
    (folder / "results.json").write_text(
        json.dumps(
            {"resolutions": results, "sensitivity": gates, "scope": LIMITATIONS},
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return results, gates
