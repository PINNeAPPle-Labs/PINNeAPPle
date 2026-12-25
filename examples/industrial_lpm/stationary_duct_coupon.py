"""Stationary laboratory rectangular coupon: native fields and grouped LPM."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.stationary_duct_coupon import (
    LIMITATIONS,
    DuctCouponConfig,
    audit,
    solve,
)

CASE_NAME = "civil_stationary_duct_coupon"
FIELDS = {
    "velocity_x_m_s": "m/s",
    "velocity_y_m_s": "m/s",
    "velocity_z_m_s": "m/s",
    "speed_m_s": "m/s",
    "pressure_gauge_pa": "Pa",
}


def config_for(g, o):
    return DuctCouponConfig(**g, **o)


def geometry(c):
    # Exact rectangular chamber and specimen faces, subdivided to actual
    # native mesh-face resolution, not a cosmetic envelope of a 2D solution.
    size = np.array((c.length_m, c.height_m, c.width_m))
    dims = np.array((c.nx, c.ny, c.nz))
    step = size / dims
    boxes = [(np.zeros(3), size)]
    if c.specimen:
        boxes.append(
            (size * np.array((1 / 3, 1 / 4, 1 / 4)), size * np.array((1 / 2, 3 / 4, 3 / 4)))
        )
    p = []
    n = []
    groups = []
    verts = []
    tris = []
    for group, (lo, hi) in enumerate(boxes):
        counts = np.rint((hi - lo) / step).astype(int)
        for d in range(3):
            a, b = [k for k in range(3) if k != d]
            for j in (0, 1):
                normal = np.zeros(3)
                normal[d] = 2 * j - 1
                for ia in range(counts[a]):
                    for ib in range(counts[b]):
                        base = lo.copy()
                        base[d] = hi[d] if j else lo[d]
                        base[a] += ia * step[a]
                        base[b] += ib * step[b]
                        corners = np.tile(base, (4, 1))
                        corners[[1, 2], a] += step[a]
                        corners[[2, 3], b] += step[b]
                        idx = len(verts)
                        verts.extend(corners)
                        orientation = np.dot(
                            np.cross(corners[1] - corners[0], corners[2] - corners[0]), normal
                        )
                        if orientation > 0:
                            tris.extend([(idx, idx + 1, idx + 2), (idx, idx + 2, idx + 3)])
                        else:
                            tris.extend([(idx, idx + 2, idx + 1), (idx, idx + 3, idx + 2)])
                        p.append(corners.mean(axis=0))
                        n.append(normal)
                        groups.append(group)
    return np.array(p), np.array(n), np.array(groups), np.array(verts), np.array(tris)


def targets(c, r):
    f = r["fluid"]
    q = r["coordinates_dimensionless"][f] * c.length_m
    vel = r["velocity_dimensionless"][f] * c.inlet_speed_m_s
    pressure = r["pressure_dimensionless"][f] * c.viscosity_pa_s * c.inlet_speed_m_s / c.length_m
    return q, np.column_stack((vel, np.linalg.norm(vel, axis=1), pressure))


def simulate_native(g, o, folder, *, config=None, manufactured=False):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c, manufactured=manufactured)
    d = audit(c, r, manufactured=manufactured)
    if (
        max(
            d[k]
            for k in (
                "continuity_max",
                "momentum_relative",
                "discrete_energy_relative",
                "boundary_face_error",
                "cell_replay_error",
                "pressure_gauge",
                "flux_relative",
            )
        )
        > 1e-7
    ):
        raise ValueError("Native Stokes verification failed")
    x, n, groups, v, t = geometry(c)
    q, y = targets(c, r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=x,
        normals=n,
        groups=groups,
        vertices_m=v,
        surface_triangles=t,
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "Native PINNeAPPle staggered conservative Stokes finite volume",
                "configuration": asdict(c),
                "manufactured": manufactured,
                "diagnostics": d,
                "scope": LIMITATIONS,
                "production_approved": False,
                "representation": "Actual 3D face fluxes, fluid/solid mask, every fluid cell centre; pressure gauge in Pa; no solid values are labels.",
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return x, n, q, y


def audit_native(path, g, o, q, target, *, config=None, manufactured=False):
    c = config_for(g, o) if config is None else config
    with np.load(path, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files if k not in ("target", "query_m")}
        q2, y = targets(c, r)
        if not np.array_equal(a["query_m"], q2) or not np.array_equal(a["target"], y):
            raise ValueError("Native saved query/label mismatch")
        if not np.allclose(q, q2, rtol=1e-6, atol=1e-8) or not np.allclose(
            target, y, rtol=1e-6, atol=1e-8
        ):
            raise ValueError("Native dataset mismatch")
        return audit(c, r, manufactured=manufactured)


def predicted_symmetry(c, predicted):
    # Independent mirror constraints for the stationary, centred specimen.
    f = np.ones((c.nx, c.ny, c.nz), bool)
    if c.specimen:
        f[c.nx // 3 : c.nx // 2, c.ny // 4 : 3 * c.ny // 4, c.nz // 4 : 3 * c.nz // 4] = False
    if predicted.shape != (int(f.sum()), 5):
        raise ValueError("Predictions not on complete native fluid cell query")
    v = np.zeros((*f.shape, 5))
    v[f] = predicted
    norms = np.array([c.inlet_speed_m_s] * 4 + [c.viscosity_pa_s * c.inlet_speed_m_s / c.length_m])
    errors = []
    for axis, component in ((1, 1), (2, 2)):
        flipped = np.flip(v, axis=axis).copy()
        flipped[..., component] *= -1
        errors.append(float(np.sqrt(np.mean(((v[f] - flipped[f]) / norms) ** 2))))
    return max(errors)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil stationary laboratory finite-span rectangular coupon",
        domain="civil viscous fluid laboratory",
        fields=FIELDS,
        field_scale=(0.001, 0.001, 0.001, 0.001, 0.03),
        characteristic_length_m=0.12,
        tolerance=0.10,
        geometry_params={
            "length_m": (0.11, 0.14),
            "height_m": (0.075, 0.095),
            "width_m": (0.080, 0.105),
        },
        operating_params={
            "inlet_speed_m_s": (0.0005, 0.001),
            "density_kg_m3": (950.0, 1050.0),
            "viscosity_pa_s": (1.8, 2.5),
        },
        reference={
            "name": "Staggered finite-volume steady creeping laboratory flow",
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


def run_convergence(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = DuctCouponConfig()
    results = {}
    for label, k in (("coarse", 1), ("medium", 2), ("fine", 3)):
        conf = replace(c, nx=6 * k, ny=4 * k, nz=4 * k)
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        d = audit_native(folder / label / "native_fields.npz", {}, {}, q, y, config=conf)
        m = replace(conf, specimen=False)
        _, _, q, y = simulate_native(
            {}, {}, folder / (label + "_manufactured"), config=m, manufactured=True
        )
        manufactured_diagnostics = audit_native(
            folder / (label + "_manufactured") / "native_fields.npz",
            {},
            {},
            q,
            y,
            config=m,
            manufactured=True,
        )
        analytic_work = (
            m.viscosity_pa_s
            * m.inlet_speed_m_s**2
            * m.length_m
            * np.pi**2
            / 4
            * (m.height_m / m.width_m + m.width_m / m.height_m)
        )
        d["manufactured_velocity_l2"] = manufactured_diagnostics["manufactured_velocity_l2"]
        d["manufactured_dissipation_w"] = manufactured_diagnostics["dissipation_w"]
        d["manufactured_analytic_dissipation_w"] = float(analytic_work)
        d["manufactured_dissipation_relative"] = float(
            abs(manufactured_diagnostics["dissipation_w"] - analytic_work) / analytic_work
        )
        results[label] = d
    gates = {}
    for key in ("mean_speed_m_s", "peak_speed_m_s", "dissipation_w", "inlet_volume_m3_s"):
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
