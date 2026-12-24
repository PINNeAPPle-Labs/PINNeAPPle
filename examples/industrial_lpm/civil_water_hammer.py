"""Native civil water-main transient LPM; actual acoustic FV labels only."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_water_hammer_fv import (
    LIMITATIONS,
    CivilWaterHammerConfig,
    aperture,
    audit,
    centreline,
    solve,
)

CASE_NAME = "civil_water_main_transient"
FIELDS = {
    "pressure_abs_pa": "Pa",
    "minimum_pressure_abs_pa": "Pa",
    "maximum_pressure_abs_pa": "Pa",
    "final_flow_m3_s": "m3/s",
}


def config_for(g, o):
    return CivilWaterHammerConfig(**g, **o, cells=96, duration_s=14.0, max_dt_s=0.025)


def surface_samples(c):
    """Actual pipe outside circular section rings on the arc-length centreline."""
    s = np.linspace(0, c.length_m, 48)
    xyz = centreline(c, s)
    tangent = np.gradient(xyz, s, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    e = np.cross(tangent, np.array([0.0, 0.0, 1.0]))
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    b = np.cross(tangent, e)
    theta = np.arange(8) * 2 * np.pi / 8
    n = np.cos(theta)[None, :, None] * e[:, None, :] + np.sin(theta)[None, :, None] * b[:, None, :]
    points = xyz[:, None, :] + (c.diameter_m / 2 + c.thickness_m) * n
    nring = len(s)
    m = len(theta)
    faces = []
    for i in range(nring - 1):
        for j in range(m):
            k = (j + 1) % m
            faces.extend(
                (
                    (i * m + j, i * m + k, (i + 1) * m + k),
                    (i * m + j, (i + 1) * m + k, (i + 1) * m + j),
                )
            )
    return points.reshape(-1, 3), n.reshape(-1, 3), np.asarray(faces, int)


def targets(r):
    p = r["pressure_abs_pa"]
    return np.column_stack((p[-1], p.min(0), p.max(0), r["flow_m3_s"][-1]))


def simulate_native(g, o, folder, *, config=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = config_for(g, o) if config is None else config
    r = solve(c)
    d = audit(c, r)
    p, n, tri = surface_samples(c)
    q = r["centreline_m"]
    y = targets(r)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        vertices_m=p,
        surface_triangles=tri,
        centreline_m=q,
    )
    np.savez_compressed(folder / "native_fields.npz", **r, target=y)
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle exact acoustic Riemann finite-volume perturbation water-main",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": LIMITATIONS,
                "geometry_semantics": "Actual smooth civil pipe centreline parameterized by arc length, outer-surface rings for geometry context; fields are cross-section averages, not 3-D CFD or wall stress.",
                "native_labels": "Final, minimum and maximum absolute cell pressure and final cross-section flow over recorded single-liquid native history.",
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
        r = {k: a[k] for k in a.files if k != "target"}
        y = targets(r)
        if (
            not np.allclose(q, r["centreline_m"], rtol=1e-6, atol=1e-6)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-6)
            or not np.array_equal(a["target"], y)
        ):
            raise ValueError("Native water-main targets or geometry mismatch")
        return audit(c, r)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil elevated elastic water-main valve transient",
        domain="civil water supply and process piping",
        fields=FIELDS,
        field_scale=(1e6, 1e6, 1e6, 0.15),
        characteristic_length_m=1200.0,
        tolerance=0.15,
        geometry_params={
            "length_m": (900.0, 1500.0),
            "diameter_m": (0.42, 0.56),
            "thickness_m": (0.008, 0.011),
            "rise_m": (3.0, 13.0),
            "elevation_amplitude_m": (4.0, 12.0),
            "lateral_amplitude_m": (22.0, 42.0),
        },
        operating_params={
            "initial_velocity_m_s": (0.45, 0.8),
            "friction_factor": (0.014, 0.022),
            "upstream_head_m": (80.0, 110.0),
            "downstream_head_m": (15.0, 30.0),
            "closure_time_s": (6.0, 10.0),
        },
        reference={
            "name": "Actual native elastic water-main acoustic FV",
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


def analytic_first_wave(c, r):
    """Independent benign frictionless pre-reflection characteristic limit.

    Exact finite-aperture boundary state normalized by q0; wave travels to
    the interior after (L-s)/a. No destructive scenario or optimization.
    """
    if c.friction_factor != 0:
        raise ValueError("Analytic first wave requires frictionless limit")
    x = r["arc_m"]
    t = r["time_s"]
    idx = int(np.argmin(abs(x - c.length_m / 2)))
    delay = (c.length_m - x[idx]) / c.wave_speed_m_s
    ret = t - delay
    a = c.wave_speed_m_s
    Z = c.impedance_pa_s_m3
    amplitude = Z * c.q0_m3_s
    tau = aperture(c, np.maximum(ret, 0.0))
    alpha = amplitude / c.steady_valve_drop_pa
    tau2 = tau * tau
    normalized = 0.5 * (np.sqrt((tau2 * alpha) ** 2 + 4 * tau2 * (1 + alpha)) - tau2 * alpha)
    expected = np.where(ret >= 0, amplitude * (1 - normalized), 0.0)
    valid = t < (c.length_m + x[idx]) / a
    predicted = r["perturbation_head_pa"][:, idx]
    err = float(
        np.linalg.norm(predicted[valid] - expected[valid])
        / max(np.linalg.norm(expected[valid]), 1e-12)
    )
    threshold = 0.1 * amplitude

    def crossing(values):
        ids = np.flatnonzero(valid & (values >= threshold))
        if len(ids) == 0 or ids[0] == 0:
            raise ValueError("First-wave arrival unavailable at benchmark support")
        i = ids[0]
        return float(
            t[i - 1] + (threshold - values[i - 1]) / (values[i] - values[i - 1]) * (t[i] - t[i - 1])
        )

    arrival = crossing(predicted)
    exact = crossing(expected)
    interval = (t[:-1] >= c.closure_time_s) & (t[:-1] < 2 * c.length_m / a)
    if not interval.any():
        raise ValueError("No admissible pre-reflection comparison")
    valve_error = float(np.max(abs(r["face_head_pa"][interval, -1] - amplitude)) / amplitude)
    return {
        "relative_trace_l2": err,
        "arrival_s": arrival,
        "exact_arrival_s": exact,
        "arrival_error_s": abs(arrival - exact),
        "physical_delay_s": delay,
        "analytic_joukowsky_delta_pa": amplitude,
        "boundary_delta_relative_error": valve_error,
    }


def run_convergence(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = replace(CivilWaterHammerConfig(), duration_s=14.0, cells=128, max_dt_s=0.003)
    configs = {
        "civil_coarse": replace(c, cells=64),
        "civil_medium": c,
        "civil_fine": replace(c, cells=256),
        "civil_medium_dt_coarse": replace(c, max_dt_s=0.012),
        "civil_medium_dt_middle": replace(c, max_dt_s=0.006),
        "civil_medium_dt_fine": replace(c, max_dt_s=0.0015),
    }
    b = replace(
        c,
        initial_velocity_m_s=0.035,
        friction_factor=0.0,
        closure_time_s=0.28,
        duration_s=1.3 * c.length_m / c.wave_speed_m_s,
        max_dt_s=0.002,
    )
    configs.update(
        {
            "analytic_coarse": replace(b, cells=64),
            "analytic_medium": replace(b, cells=128),
            "analytic_fine": replace(b, cells=256),
        }
    )
    out = {}
    for name, conf in configs.items():
        _, _, q, y = simulate_native({}, {}, folder / name, config=conf)
        d = audit_native(folder / name / "native_fields.npz", {}, {}, q, y, config=conf)
        with np.load(folder / name / "native_fields.npz", allow_pickle=False) as a:
            d["final_mean_pressure_abs_pa"] = float(a["pressure_abs_pa"][-1].mean())
            d["final_mean_flow_m3_s"] = float(a["flow_m3_s"][-1].mean())
            d["dt_s"] = float(np.diff(a["time_s"]).max())
            if name.startswith("analytic"):
                d.update(analytic_first_wave(conf, a))
        out[name] = {"cells": conf.cells, **d}
        (folder / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    return out
