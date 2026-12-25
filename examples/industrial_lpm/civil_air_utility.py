"""Separate stationary compressed-air utility, actual transient native labels.

Query x is an explicitly scaled time coordinate, not an axial gas field.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_air_utility import (
    CP,
    CV,
    LIMITATIONS,
    AirUtilityConfig,
    R,
    audit,
    duty,
    mesh,
    solve,
)

CASE_NAME = "civil_stationary_air_utility"
FIELDS = {
    "receiver_pressure_pa": "Pa",
    "receiver_gas_temperature_k": "K",
    "mean_wall_temperature_k": "K",
    "receiver_mass_kg": "kg",
    "cumulative_compressor_work_j": "J",
    "cumulative_aftercooler_heat_j": "J",
    "cumulative_wall_heat_j": "J",
}


def config_for(g, o):
    return AirUtilityConfig(**g, **o)


def geometry(c):
    # Actual outer surface of cylinder and hemispherical heads. Numerical
    # thermal model uses the same analytic barrel-plus-head area and volume.
    radius = c.inner_radius_m + c.wall_m
    phi = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    rings = []
    norms = []
    for a in np.linspace(-np.pi / 2, 0, 9)[1:]:
        x = radius * np.sin(a)
        rr = radius * np.cos(a)
        rings.append(np.column_stack((np.full_like(phi, x), rr * np.cos(phi), rr * np.sin(phi))))
        norms.append(
            np.column_stack(
                (np.full_like(phi, np.sin(a)), np.cos(a) * np.cos(phi), np.cos(a) * np.sin(phi))
            )
        )
    for x in np.linspace(0, c.barrel_length_m, 13)[1:-1]:
        rings.append(
            np.column_stack((np.full_like(phi, x), radius * np.cos(phi), radius * np.sin(phi)))
        )
        norms.append(np.column_stack((np.zeros_like(phi), np.cos(phi), np.sin(phi))))
    for a in np.linspace(0, np.pi / 2, 9)[:-1]:
        x = c.barrel_length_m + radius * np.sin(a)
        rr = radius * np.cos(a)
        rings.append(np.column_stack((np.full_like(phi, x), rr * np.cos(phi), rr * np.sin(phi))))
        norms.append(
            np.column_stack(
                (np.full_like(phi, np.sin(a)), np.cos(a) * np.cos(phi), np.cos(a) * np.sin(phi))
            )
        )
    p = np.vstack([[-radius, 0, 0], *rings, [c.barrel_length_m + radius, 0, 0]])
    n = np.vstack([[-1, 0, 0], *norms, [1, 0, 0]])
    faces = []
    for i in range(32):
        j = (i + 1) % 32
        faces.append((0, 1 + j, 1 + i))
        for k in range(len(rings) - 1):
            a = 1 + k * 32 + i
            b = 1 + k * 32 + j
            faces.extend([(a, b, b + 32), (a, b + 32, a + 32)])
        faces.append((len(p) - 1, 1 + (len(rings) - 1) * 32 + i, 1 + (len(rings) - 1) * 32 + j))
    return p, n, np.array(faces)


def targets(c, r):
    t = r["time_s"]
    q = np.column_stack([t / c.duration_s * c.barrel_length_m, np.zeros_like(t), np.zeros_like(t)])
    v = r["temperature_k"]
    cap = r["wall_capacity_j_k"]
    wall = v[:, 1:] @ cap / cap.sum()
    dt = np.diff(t)
    f = r["midpoint_flux"]

    def cumulative(a):
        return np.r_[0.0, np.cumsum(dt * a)]

    y = np.column_stack(
        [
            r["pressure_pa"],
            v[:, 0],
            wall,
            r["gas_mass_kg"],
            cumulative(f[:, 4]),
            cumulative(f[:, 5]),
            cumulative(r["wall_face_heat_w"][:, -1]),
        ]
    )
    return q, y


def simulate_native(g, o, folder, *, config=None, blowdown=False):
    c = config if config is not None else config_for(g, o)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c, blowdown=blowdown)
    d = audit(c, r, blowdown=blowdown)
    p, n, tri = geometry(c)
    q, y = targets(c, r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        vertices_m=p,
        surface_triangles=tri,
        groups=np.zeros(len(p), int),
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "Native implicit midpoint ideal-gas receiver and radial wall thermal finite volume",
                "configuration": asdict(c),
                "blowdown": blowdown,
                "diagnostics": d,
                "scope": LIMITATIONS,
                "production_approved": False,
                "query_semantics": "x=barrel_length*t/duration, y=z=0: temporal encoding ONLY; no spatial axial field. Wall mean capacity-weighted; complete wall radial thermal history in native archive.",
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    # Fixed geometry context stride; full outer surface remains archived.
    return p[::2], n[::2], q, y


def audit_native(path, g, o, q, target, *, config=None, blowdown=False):
    c = config if config is not None else config_for(g, o)
    with np.load(path, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files if k not in ("query_m", "target")}
        q2, y = targets(c, r)
        if not np.array_equal(a["query_m"], q2) or not np.array_equal(a["target"], y):
            raise ValueError("native receiver query/label mismatch")
        if not np.allclose(q, q2, rtol=1e-6, atol=1e-8) or not np.allclose(
            target, y, rtol=1e-6, atol=1e-7
        ):
            raise ValueError("native receiver dataset mismatch")
        return audit(c, r, blowdown=blowdown)


def prediction_gates(c, q, pred):
    t = np.linspace(0, c.duration_s, c.steps + 1)
    if pred.shape != (len(t), 7) or not np.allclose(
        q[:, 0], t / c.duration_s * c.barrel_length_m, rtol=1e-6, atol=1e-8
    ):
        raise ValueError("complete temporal query required")
    p, tg, tw, m, w, cool, wall = pred.T
    vol, _, _, cap, _ = mesh(c)
    dt = np.diff(t)
    m0 = c.initial_pa * vol / (R * c.ambient_k)
    rates = np.array([duty(c, tm) for tm in (t[1:] + t[:-1]) / 2])
    exact_m = np.r_[m0, m0 + np.cumsum(dt * (rates[:, 0] - rates[:, 1]))]
    gross_in = np.r_[0.0, np.cumsum(dt * rates[:, 0] * CP * c.ambient_k)]
    gross_out = np.r_[0.0, np.cumsum(dt * rates[:, 1] * CP * (tg[:-1] + tg[1:]) / 2)]
    change = m * CV * tg - m0 * CV * c.ambient_k + cap.sum() * (tw - c.ambient_k)
    ledger = change - (gross_in + w - cool - wall - gross_out)
    return {
        "eos_relative": float(np.max(abs(p - m * R * tg / vol)) / c.initial_pa),
        "mass_relative": float(np.max(abs(m - exact_m)) / m0),
        "system_energy_relative": float(np.max(abs(ledger)) / max(1, gross_in[-1], gross_out[-1])),
        "initial_temperature_error_k": float(
            max(abs(tg[0] - c.ambient_k), abs(tw[0] - c.ambient_k))
        ),
        "initial_energy_error_j": float(max(abs(w[0]), abs(cool[0]), abs(wall[0]))),
        "negative_work_increment_j": float(max(0.0, -np.diff(w).min(), -np.diff(cool).min())),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Stationary civil compressed-air utility (time-encoded query)",
        domain="civil workshop/process thermal utility",
        fields=FIELDS,
        field_scale=(2e5, 300.0, 300.0, 1.0, 5e4, 5e4, 1e4),
        characteristic_length_m=1.2,
        tolerance=0.10,
        geometry_params={
            "barrel_length_m": (1.0, 1.4),
            "inner_radius_m": (0.31, 0.36),
            "wall_m": (0.005, 0.008),
        },
        operating_params={
            "ambient_k": (290.0, 300.0),
            "inlet_kg_s": (0.0034, 0.0042),
            "demand_kg_s": (0.0016, 0.0020),
            "compressor_efficiency": (0.70, 0.80),
            "cooler_ua_w_k": (5.0, 9.0),
            "inner_h_w_m2_k": (5.0, 9.0),
            "outer_h_w_m2_k": (4.0, 7.0),
        },
        reference={
            "name": "Conservative implicit midpoint receiver/wall CV energy balance",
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
    c = AirUtilityConfig()
    result = {}
    for family, settings in (
        ("space", [(1, 320), (2, 320), (4, 320)]),
        ("time", [(4, 40), (4, 80), (4, 160)]),
        ("blowdown", [(2, 20), (2, 40), (2, 80)]),
    ):
        ds = {}
        for label, (n, nt) in zip(("coarse", "medium", "fine"), settings, strict=True):
            conf = replace(c, wall_cells=n, steps=nt)
            actual = family == "blowdown"
            if actual:
                conf = replace(
                    conf,
                    initial_pa=180000.0,
                    inlet_kg_s=0.0,
                    demand_kg_s=0.0005,
                    inner_h_w_m2_k=0.0,
                    outer_h_w_m2_k=0.0,
                    cooler_ua_w_k=0.0,
                )
            path = folder / (family + "_" + label)
            _, _, q, y = simulate_native({}, {}, path, config=conf, blowdown=actual)
            ds[label] = audit_native(
                path / "native_fields.npz", {}, {}, q, y, config=conf, blowdown=actual
            )
        result[family] = ds
    sensitivity = {}
    for family in ("space", "time"):
        sensitivity[family] = {}
        for k in (
            "max_pressure_pa",
            "max_gas_k",
            "shaft_work_j",
            "aftercooler_heat_j",
            "wall_ambient_heat_j",
        ):
            a, b = [result[family][level][k] for level in ("medium", "fine")]
            diff = abs(a - b) / max(abs(b), 1e-30)
            sensitivity[family][k] = {
                "medium_fine_relative": diff,
                "threshold": 0.03,
                "passed": bool(diff <= 0.03),
            }
    output = {"resolutions": result, "sensitivity": sensitivity, "scope": LIMITATIONS}
    (folder / "results.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    return output
