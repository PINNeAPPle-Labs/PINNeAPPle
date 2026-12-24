"""Civil solid rotor / hub / pad 3D thermal native LPM."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_rotor_pad_thermal import (
    LIMITATIONS,
    CivilBrakeConfig,
    audit,
    operators,
    solve,
)

CASE_NAME = "civil_solid_rotor_pad_thermal"
FIELDS = {
    "peak_temperature_k": "K",
    "final_temperature_k": "K",
    "time_of_peak_s": "s",
    "total_ambient_heat_j": "J",
}


def config_for(g, o):
    return CivilBrakeConfig(**g, **o)


def geometry(c):
    geo, off, on, contacts, exposed = operators(c)
    rf, zf, tf, mat, ids, ijk, xyz, volume, cap, k = geo
    surfaces = [(a, axis, sign) for a, A, dist, axis, sign in exposed]
    for a, b, *_ in contacts:
        surfaces.extend([(a, 1, 1), (b, 1, -1)])
    points = []
    normals = []
    vertices = []
    tri = []
    groups = []
    for a, axis, sign in surfaces:
        i, j, itheta = ijk[a]
        r0, r1 = rf[i : i + 2]
        z0, z1 = zf[j : j + 2]
        t0, t1 = tf[itheta : itheta + 2]
        tc = (t0 + t1) / 2
        if axis == 0:
            rr = r1 if sign > 0 else r0
            loc = [(rr, t0, z0), (rr, t1, z0), (rr, t1, z1), (rr, t0, z1)]
            n = np.array([np.cos(tc), np.sin(tc), 0]) * sign
        elif axis == 1:
            zz = z1 if sign > 0 else z0
            loc = [(r0, t0, zz), (r1, t0, zz), (r1, t1, zz), (r0, t1, zz)]
            n = np.array([0.0, 0.0, sign])
        else:
            tt = t1 if sign > 0 else t0
            loc = [(r0, tt, z0), (r1, tt, z0), (r1, tt, z1), (r0, tt, z1)]
            n = np.array([-np.sin(tt), np.cos(tt), 0.0]) * sign
        p = np.array([[r * np.cos(t), r * np.sin(t), z] for r, t, z in loc])
        offidx = len(vertices)
        vertices.extend(p)
        pts = (offidx, offidx + 1, offidx + 2, offidx + 3)
        if np.dot(np.cross(p[1] - p[0], p[2] - p[0]), n) > 0:
            tri.extend([pts[:3], (pts[0], pts[2], pts[3])])
        else:
            tri.extend([pts[:3][::-1], (pts[0], pts[3], pts[2])])
        points.append(p.mean(0))
        normals.append(n)
        groups.append(mat[i, j, itheta])
    return np.array(points), np.array(normals), np.array(vertices), np.array(tri), np.array(groups)


def targets(c, r):
    u = r["temperature_rise_k"]
    t = r["time_s"]
    dt = t[1] - t[0]
    heat = float(r["ambient_loss_w"].sum() * dt)
    return r["cell_centers_m"], np.column_stack(
        [
            c.ambient_k + u.max(0),
            c.ambient_k + u[-1],
            t[np.argmax(u, axis=0)],
            np.full(u.shape[1], heat),
        ]
    )


def simulate_native(g, o, folder, *, config=None, uniform_source=False):
    c = config if config is not None else config_for(g, o)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c, uniform_source=uniform_source)
    d = audit(c, r, uniform_source=uniform_source)
    p, n, v, t, groups = geometry(c)
    q, y = targets(c, r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        vertices_m=v,
        surface_triangles=t,
        groups=groups,
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "Native 3D cylindrical finite volume thermal/rotor material advection",
                "configuration": asdict(c),
                "diagnostics": d,
                "uniform_source": uniform_source,
                "scope": LIMITATIONS,
                "production_approved": False,
                "query_semantics": "All material cell centers, peak and final temperature, earliest discrete time of cell peak, scalar ambient loss repeated. Full temperature history and exact curved cell volumes archived. Surface context faceted actual face corners; rotor and finite pads.",
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return p[::3], n[::3], q, y


def audit_native(path, g, o, q, target, *, config=None, uniform_source=False):
    c = config if config is not None else config_for(g, o)
    with np.load(path, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files if k not in ("query_m", "target")}
        q2, y = targets(c, r)
        if not np.array_equal(a["query_m"], q2) or not np.array_equal(a["target"], y):
            raise ValueError("native rotor thermal query/target mismatch")
        if not np.allclose(q, q2, rtol=1e-6, atol=1e-8) or not np.allclose(
            target, y, rtol=1e-6, atol=1e-8
        ):
            raise ValueError("native rotor thermal dataset mismatch")
        return audit(c, r, uniform_source=uniform_source)


def prediction_gates(c, q, pred):
    geo, *_ = operators(c)
    xyz, cap = geo[6], geo[8]
    if pred.shape != (len(xyz), 4) or not np.allclose(q, xyz, rtol=1e-6, atol=1e-8):
        raise ValueError("complete active material cell query required")
    peak, final, tmax, heat = pred.T
    storage = cap @ (final - c.ambient_k)
    energy = c.heat_power_w * 0.4 * c.duration_s
    return {
        "peak_final_violation_k": float(max(0.0, np.max(final - peak))),
        "below_ambient_k": float(max(0.0, c.ambient_k - min(peak.min(), final.min()))),
        "peak_time_violation_s": float(max(0.0, -tmax.min(), tmax.max() - c.duration_s)),
        "scalar_heat_spread_j": float(np.ptp(heat)),
        "negative_heat_j": float(max(0.0, -heat.min())),
        "energy_relative": float(abs(storage + heat.mean() - energy) / max(energy, 1.0)),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil slow laboratory solid rotor and finite opposed pads",
        domain="civil passenger-car rotor thermal laboratory",
        fields=FIELDS,
        field_scale=(350.0, 350.0, 20.0, 10000.0),
        characteristic_length_m=0.16,
        tolerance=0.10,
        geometry_params={
            "radius_m": (0.14, 0.17),
            "disc_thickness_m": (0.018, 0.026),
            "pad_thickness_m": (0.006, 0.010),
            "hub_extension_m": (0.005, 0.009),
        },
        operating_params={
            "cooling_h": (45.0, 85.0),
            "contact_h": (1800.0, 3000.0),
            "heat_power_w": (3200.0, 6200.0),
            "rotor_fraction": (0.80, 0.90),
            "angular_speed_rad_s": (2.0, 5.0),
        },
        reference={
            "name": "Native three-dimensional cylindrical FV thermal bench rotor",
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
    c = CivilBrakeConfig()
    results = {}
    # Spatial and time sensitivity independently varied. This is upwind
    # angular transport; local peaks may remain sensitive, not a certification.
    for family, configs in (
        (
            "space",
            [
                replace(c, nt=400, ntheta=n, radial_refinement=k, axial_refinement=k)
                for n, k in ((12, 1), (24, 2), (48, 3))
            ],
        ),
        (
            "time",
            [
                replace(c, nt=n, ntheta=24, radial_refinement=1, axial_refinement=1)
                for n in (100, 200, 400)
            ],
        ),
    ):
        results[family] = {}
        for label, conf in zip(("coarse", "medium", "fine"), configs, strict=True):
            path = folder / (family + "_" + label)
            _, _, q, y = simulate_native({}, {}, path, config=conf)
            d = audit_native(path / "native_fields.npz", {}, {}, q, y, config=conf)
            d["active_cells"] = len(q)
            results[family][label] = d
    uniform = replace(c, cooling_h=0, nt=100)
    _, _, q, y = simulate_native(
        {}, {}, folder / "insulated_uniform", config=uniform, uniform_source=True
    )
    analytic = audit_native(
        folder / "insulated_uniform" / "native_fields.npz",
        {},
        {},
        q,
        y,
        config=uniform,
        uniform_source=True,
    )
    sensitivity = {}
    for family in ("space", "time"):
        sensitivity[family] = {}
        for k in ("rotor_max_k", "pad_max_k", "rotor_final_mean_k", "ambient_heat_j"):
            a, b = [results[family][level][k] for level in ("medium", "fine")]
            # Temperature changes judged on temperature rise above ambient,
            # not absolute Kelvin which would hide discretization sensitivity.
            if k.endswith("_k"):
                a -= c.ambient_k
                b -= c.ambient_k
            diff = abs(a - b) / max(abs(b), 1e-30)
            sensitivity[family][k] = {
                "relative_change": diff,
                "threshold": 0.03,
                "passed": bool(diff <= 0.03),
            }
    out = {
        "resolutions": results,
        "sensitivity": sensitivity,
        "insulated_uniform": analytic,
        "scope": LIMITATIONS,
    }
    (folder / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    return out
