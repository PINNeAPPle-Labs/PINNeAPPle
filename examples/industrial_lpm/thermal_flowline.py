"""Native thermal flowline LPM adapter and independent archive audit."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np

from pinneapple_simulation.oilfield.thermal_flowline import (
    LIMITATIONS,
    ThermalFlowlineConfig,
    ThermalFlowlineResult,
    audit_thermal_flowline,
    geometry,
    solve_thermal_flowline,
)

CASE_NAME = "thermal_gas_liquid_flowline"
FIELDS = {
    "pressure_pa": "Pa",
    "gas_volume_fraction": "fraction",
    "axial_velocity_m_s": "m/s",
    "temperature_k": "K",
    "wall_temperature_k": "K",
    "sampled_peak_temperature_k": "K",
}


def config_for(g, o):
    return ThermalFlowlineConfig(**g, **o)


def surface_geometry(c, folder):
    """Swept faceted pipe envelope for real 1-D centerline; no 3-D CFD mesh."""
    _, stations, diameter, *_ = geometry(c)
    query = 0.5 * (stations[:-1] + stations[1:])
    tangent = np.diff(stations, axis=0) / (c.length_m / c.cells)
    tangent = np.vstack((tangent[0], 0.5 * (tangent[:-1] + tangent[1:]), tangent[-1]))
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    n1 = np.broadcast_to(np.array([0.0, 1.0, 0.0]), tangent.shape)
    n2 = np.cross(tangent, n1)
    sectors = 16
    theta = 2 * np.pi * np.arange(sectors) / sectors
    radius = diameter[:, None, None] / 2
    rings = stations[:, None, :] + radius * (
        np.cos(theta)[None, :, None] * n1[:, None, :]
        + np.sin(theta)[None, :, None] * n2[:, None, :]
    )
    verts = np.vstack((rings.reshape(-1, 3), stations[[0, -1]]))
    faces = []
    for k in range(c.cells):
        for j in range(sectors):
            jj = (j + 1) % sectors
            a, b = k * sectors + j, k * sectors + jj
            d, e = (k + 1) * sectors + j, (k + 1) * sectors + jj
            faces.extend(((a, b, e), (a, e, d)))
    last = c.cells * sectors
    for j in range(sectors):
        jj = (j + 1) % sectors
        faces.append((len(verts) - 2, jj, j))
        faces.append((len(verts) - 1, last + j, last + jj))
    faces = np.asarray(faces, dtype=int)
    tri = verts[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    points = tri.mean(axis=1)
    np.savez_compressed(
        folder / "geometry.npz",
        vertices_m=verts,
        surface_triangles=faces,
        surface_points_m=points,
        surface_normals=normals,
        centerline_m=stations,
    )
    with (folder / "surface.obj").open("w") as f:
        f.write("# 1-D pipe centerline display envelope, not a 3-D FV mesh\n")
        for v in verts:
            f.write("v " + " ".join(map(str, v)) + "\n")
        for face in faces:
            f.write("f " + " ".join(map(str, face + 1)) + "\n")
    return points, normals, query


def targets(r):
    return np.column_stack(
        (
            r.pressure_pa[-1],
            r.gas_fraction[-1],
            r.velocity_m_s[-1],
            r.temperature_k[-1],
            r.wall_temperature_k[-1],
            r.temperature_k.max(axis=0),
        )
    )


def native_fields(g, o, folder):
    c = config_for(g, o)
    r = solve_thermal_flowline(c)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    points, normals, query = surface_geometry(c, folder)
    target = targets(r)
    np.savez_compressed(
        folder / "native_fields.npz",
        **{f.name: getattr(r, f.name) for f in fields(r) if f.name != "config"},
        lpm_query_m=query,
        lpm_target=target,
    )
    meta = {
        "solver": "PINNeAPPle quasi-1D total-energy thermal homogeneous gas/liquid FV",
        "solver_module": "pinneapple_simulation.oilfield.thermal_flowline",
        "scheme_version": 1,
        "configuration": asdict(c),
        "geometry": g,
        "operating": o,
        "diagnostics": r.diagnostics(),
        "limitations": LIMITATIONS,
        "query_semantics": "Actual centerline cross-section mean fields; swept display envelope, not 3D CFD. Peak temperature sampled at report times.",
    }
    (folder / "provenance.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    return points, normals, query, target


def audit_native(path, g, o, query, target):
    """Reconstruct geometry, EOS and every step's separate storage ledger."""
    c = config_for(g, o)
    with np.load(path, allow_pickle=False) as saved:
        d = dict(saved)
    required = {f.name for f in fields(ThermalFlowlineResult) if f.name != "config"}
    if not required.issubset(d) or any(not np.isfinite(d[k]).all() for k in required):
        raise ValueError("missing or nonfinite native thermal flowline evidence")
    r = ThermalFlowlineResult(c, **{k: d[k] for k in required})
    n = len(r.step_time_s) - 1
    if (
        r.state.shape != (c.snapshots, c.cells, 4)
        or r.wall_temperature_k.shape != (c.snapshots, c.cells)
        or r.step_storage.shape != (n + 1, 5)
        or r.step_boundary_integrals.shape != (n, 2, 4)
        or np.any(np.diff(r.step_time_s) <= 0)
        or r.step_time_s[0] != 0
        or not np.isclose(r.step_time_s[-1], c.duration_s, rtol=0, atol=1e-9)
        or not np.allclose(r.time_s, np.linspace(0, c.duration_s, c.snapshots), rtol=0, atol=1e-10)
        or any(
            d[k].shape != (n,)
            for k in required
            if k.startswith("step_")
            and k not in {"step_time_s", "step_storage", "step_boundary_integrals"}
        )
    ):
        raise ValueError("native history shape or time mismatch")
    s, xyz, diameter, _, V, _, Cw, *_ = geometry(c)
    for k, v in (
        ("face_station_m", s),
        ("face_xyz_m", xyz),
        ("face_diameter_m", diameter),
        ("volume_m3", V),
        ("wall_capacity_j_k", Cw),
    ):
        if not np.allclose(d[k], v, rtol=1e-12, atol=1e-10):
            raise ValueError("native geometry mismatch")
    # Independent EOS using reported primitives rather than same quadratic inversion.
    p, a, u, T = r.pressure_pa, r.gas_fraction, r.velocity_m_s, r.temperature_k
    mg, ml, mom, E = np.moveaxis(r.state, -1, 0)
    rho = mg + ml
    gas_vol = mg * c.gas_r * T / p
    liq_vol = ml * c.liquid_r * T / (p + c.liquid_pinf_pa)
    expected_E = (
        (mg * c.gas_cv + ml * c.liquid_cv) * T + c.liquid_pinf_pa * liq_vol + mom * mom / (2 * rho)
    )
    if (
        np.any(mg < 0)
        or np.any(ml < 0)
        or np.any((p < 2e5) | (p > 2e7))
        or np.any((T < 220) | (T > 500))
        or np.any((a < 0) | (a > 1))
        or np.any(r.step_friction_conversion_j < -1e-9)
        or np.any((r.wall_temperature_k < 220) | (r.wall_temperature_k > 500))
        or not np.allclose(gas_vol + liq_vol, 1, rtol=1e-11, atol=1e-11)
        or not np.allclose(a, gas_vol, rtol=1e-11, atol=1e-11)
        or not np.allclose(u, mom / rho, rtol=1e-11, atol=1e-11)
        or not np.allclose(E, expected_E, rtol=1e-11, atol=1e-5)
    ):
        raise ValueError("native thermal equilibrium/EOS mismatch")
    if not all(
        np.allclose(x, y, rtol=1e-6, atol=1e-6)
        for x, y in (
            (query, 0.5 * (xyz[:-1] + xyz[1:])),
            (d["lpm_query_m"], query),
            (target, targets(r)),
            (d["lpm_target"], target),
        )
    ):
        raise ValueError("native labels mismatch")
    v = max(audit_thermal_flowline(r).values())
    if v > 1e-8:
        raise ValueError("native thermal flowline conservation evidence mismatch")
    return v


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Variable-area thermal gas-liquid flowline",
        domain="civil oil/gas flow assurance",
        fields=FIELDS,
        field_scale=(5e6, 1.0, 5.0, 330.0, 330.0, 330.0),
        characteristic_length_m=400.0,
        geometry_params={
            "length_m": (280.0, 360.0),
            "diameter_m": (0.15, 0.22),
            "diameter_variation": (0.10, 0.23),
            "incline_sine": (0.025, 0.06),
            "wall_thickness_m": (0.006, 0.011),
        },
        operating_params={
            "initial_gas_fraction": (0.24, 0.42),
            "inlet_head_pa": (25000.0, 45000.0),
            "inlet_pulse_pa": (15000.0, 35000.0),
            "gas_fraction_pulse": (0.05, 0.14),
            "outlet_pulse_pa": (18000.0, 35000.0),
            "darcy_friction": (0.018, 0.035),
            "duration_s": (42.0, 58.0),
            "initial_temperature_k": (315.0, 333.0),
            "inlet_temperature_pulse_k": (8.0, 18.0),
            "ambient_k": (282.0, 295.0),
            "inside_h": (100.0, 190.0),
            "outside_h": (12.0, 28.0),
        },
        tolerance=0.15,
        reference={
            "name": "PINNeAPPle thermal equilibrium quasi-1D FV",
            "implements": "solver",
            "provenance": "Two separate partial masses, momentum, total energy, dynamic wall, geometry and independent ledger audit.",
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("unsafe native label")
        points, normals, q, t = native_fields(
            spec.geometry, spec.operating, Path(native_dir) / spec.label
        )
        return pp.lpm.case(spec, points=points, normals=normals, query=q, target=t)

    return p, simulate
