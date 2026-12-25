"""Grouped native civil porous-screen bank research LPM and provenance."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_porous_screen_bank import (
    LIMITATIONS,
    PorousScreenConfig,
    audit,
    conductances,
    geometry,
    series_limit,
    solve,
)

CASE_NAME = "civil_porous_screen_bank"
FIELDS = {
    "pressure_gauge_pa": "Pa",
    "velocity_x_m_s": "m/s",
    "velocity_y_m_s": "m/s",
    "speed_m_s": "m/s",
}


def config_for(g, o):
    return PorousScreenConfig(**g, **o)


def surfaces(c):
    dims = np.array([c.length_m, c.height_m, c.depth_m])
    boxes = [(np.zeros(3), dims)]
    if c.layout != "uniform":
        y1 = 2 / 3 if c.layout == "segmented" else 1.0
        y2 = 1 / 3 if c.layout == "segmented" else 0.0
        boxes.extend(
            [
                (dims * np.array([1 / 4, 0, 0]), dims * np.array([1 / 3, y1, 1])),
                (dims * np.array([2 / 3, y2, 0]), dims * np.array([3 / 4, 1, 1])),
            ]
        )
    p = []
    n = []
    groups = []
    vertices = []
    triangles = []
    for group, (lo, hi) in enumerate(boxes):
        for axis in range(3):
            a, b = [d for d in range(3) if d != axis]
            for side in (0, 1):
                normal = np.zeros(3)
                normal[axis] = 2 * side - 1
                for ia in range(6):
                    for ib in range(6):
                        step = (hi - lo) / 6
                        base = lo.copy()
                        base[axis] = hi[axis] if side else lo[axis]
                        base[a] += ia * step[a]
                        base[b] += ib * step[b]
                        corners = np.tile(base, (4, 1))
                        corners[[1, 2], a] += step[a]
                        corners[[2, 3], b] += step[b]
                        idx = len(vertices)
                        vertices.extend(corners)
                        if (
                            np.dot(
                                np.cross(corners[1] - corners[0], corners[2] - corners[0]), normal
                            )
                            > 0
                        ):
                            triangles.extend([(idx, idx + 1, idx + 2), (idx, idx + 2, idx + 3)])
                        else:
                            triangles.extend([(idx, idx + 2, idx + 1), (idx, idx + 3, idx + 2)])
                        p.append(corners.mean(axis=0))
                        n.append(normal)
                        groups.append(group)
    return np.array(p), np.array(n), np.array(groups), np.array(vertices), np.array(triangles)


def target_fields(c, r):
    q = np.column_stack((r["x_m"].ravel(), r["y_m"].ravel(), np.full(c.nx * c.ny, c.depth_m / 2)))
    u = r["u_m_s"].ravel()
    v = r["v_m_s"].ravel()
    return q, np.column_stack((r["pressure_gauge_pa"].ravel(), u, v, np.hypot(u, v)))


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
                "local_continuity_relative",
                "global_continuity_relative",
                "darcy_face_relative",
                "sealed_boundary_relative",
                "work_relative",
                "pressure_bound_violation_pa",
                "cell_velocity_replay_m_s",
            )
        )
        > 1e-8
        or d["pore_re_proxy"] > 0.1
    ):
        raise ValueError("Native pressure flow evidence failed")
    x, n, g, v, t = surfaces(c)
    q, y = target_fields(c, r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz", points_m=x, normals=n, groups=g, vertices_m=v, surface_triangles=t
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle 2D conservative depth-integrated Darcy FV",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": LIMITATIONS,
                "production_approved": False,
                "representation": "True material screen segments embedded over uniform depth. Native pressure cell fields and signed volume fluxes. Surface extrusion is geometry context; no resolved 3D gradients.",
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
            or not np.allclose(target, y, rtol=1e-6, atol=1e-8)
        ):
            raise ValueError("Native archive/dataset mismatch")
        return audit(c, r)


def predicted_ledger(c, predicted):
    """Independent face equations applied to unmodified learned pressure."""
    _, _, k = geometry(c)
    if predicted.shape != (k.size, 4):
        raise ValueError("Prediction must cover every native cell in fixed order")
    p = predicted[:, 0].reshape(k.shape)
    gx, gy = conductances(c, k)
    fx = np.zeros_like(gx)
    fy = np.zeros_like(gy)
    fx[0] = gx[0] * (c.inlet_gauge_pa - p[0])
    fx[-1] = gx[-1] * p[-1]
    fx[1:-1] = gx[1:-1] * (p[:-1] - p[1:])
    fy[:, 1:-1] = gy[:, 1:-1] * (p[:, :-1] - p[:, 1:])
    qin = float(fx[0].sum())
    qout = float(fx[-1].sum())
    scale = max(abs(qin), abs(qout), 1e-30)
    u = 0.5 * (fx[1:] + fx[:-1]) / (c.height_m / c.ny * c.depth_m)
    v = 0.5 * (fy[:, 1:] + fy[:, :-1]) / (c.length_m / c.nx * c.depth_m)
    vv = np.column_stack((u.ravel(), v.ravel()))
    vscale = max(float(np.linalg.norm(vv)), 1e-30)
    power = float(np.sum(fx * fx / gx) + np.sum(fy[:, 1:-1] ** 2 / gy[:, 1:-1]))
    work = qin * c.inlet_gauge_pa
    return {
        "local_continuity_relative": float(
            np.max(abs(np.diff(fx, axis=0) + np.diff(fy, axis=1))) / scale
        ),
        "global_continuity_relative": abs(qin - qout) / scale,
        "work_relative": abs(power - work) / max(abs(power), abs(work), 1e-30),
        "velocity_consistency_relative": float(np.linalg.norm(vv - predicted[:, 1:3]) / vscale),
        "pressure_bound_violation_pa": float(max(0.0, -p.min(), p.max() - c.inlet_gauge_pa)),
        "speed_identity_m_s": float(
            np.max(abs(np.linalg.norm(predicted[:, 1:3], axis=1) - predicted[:, 3]))
        ),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Stationary civil porous ventilation screen specimen",
        domain="Civil passive porous ventilation laboratory",
        fields=FIELDS,
        field_scale=(10.0, 0.001, 0.001, 0.001),
        characteristic_length_m=0.6,
        tolerance=0.10,
        geometry_params={"length_m": (0.5, 0.7), "height_m": (0.2, 0.3), "depth_m": (0.08, 0.12)},
        operating_params={
            "inlet_gauge_pa": (7.0, 15.0),
            "bulk_permeability_m2": (0.8e-9, 1.2e-9),
            "screen_permeability_m2": (0.8e-10, 1.2e-10),
            "viscosity_pa_s": (1.6e-5, 2e-5),
        },
        reference={
            "name": "Conservative pressure-potential Darcy FV and exact layered series limit",
            "implements": "solver",
            "provenance": LIMITATIONS,
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("Unsafe label")
        x, n, q, y = simulate_native(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        return pp.lpm.case(spec, points=x, normals=n, query=q, target=y)

    return p, simulate


def run_convergence(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = PorousScreenConfig()
    results = {}
    for label, n in (("coarse", 1), ("medium", 2), ("fine", 4)):
        conf = replace(c, nx=12 * n, ny=6 * n)
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        d = audit_native(folder / label / "native_fields.npz", {}, {}, q, y, config=conf)
        ref = replace(conf, layout="layered")
        _, _, q, y = simulate_native({}, {}, folder / (label + "_series"), config=ref)
        d["series_exact_volume_m3_s"] = series_limit(ref)
        d["series_limit_relative"] = audit_native(
            folder / (label + "_series") / "native_fields.npz", {}, {}, q, y, config=ref
        )["series_limit_relative"]
        results[label] = d
    gates = {}
    for key in (
        "inlet_volume_m3_s",
        "dissipation_w",
        "mean_speed_m_s",
        "peak_speed_m_s",
        "mean_transverse_speed_m_s",
    ):
        a, b = results["medium"][key], results["fine"][key]
        rel = abs(a - b) / max(abs(b), 1e-30)
        gates[key] = {"relative_change": rel, "threshold": 0.10, "passed": rel <= 0.10}
    (folder / "results.json").write_text(
        json.dumps(
            {"resolutions": results, "sensitivity": gates, "scope": LIMITATIONS},
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return results, gates
