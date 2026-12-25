"""3D stationary civil viscous distributor: grouped LPM and raw face archive."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_stationary_flow_distributor import (
    LIMITATIONS,
    FlowDistributorConfig,
    audit,
    rectangular_duct_limit,
    solve,
)

CASE_NAME = "civil_stationary_flow_distributor"
FIELDS = {
    "pressure_pa": "Pa",
    "velocity_x_m_s": "m/s",
    "velocity_y_m_s": "m/s",
    "velocity_z_m_s": "m/s",
    "speed_m_s": "m/s",
}


def config_for(g, o):
    return FlowDistributorConfig(**g, **o)


def surfaces(c):
    size = np.array((c.length_m, c.height_m, c.width_m))
    dims = np.array((c.nx, c.ny, c.nz))
    step = size / dims
    boxes = [(np.zeros(3), size)]
    if c.divider:
        boxes.append((size * np.array((1 / 2, 1 / 3, 0)), size * np.array((1, 1 / 2, 1))))
    p = []
    normals = []
    groups = []
    vertices = []
    triangles = []
    for group, (lo, hi) in enumerate(boxes):
        counts = np.rint((hi - lo) / step).astype(int)
        for d in range(3):
            a, b = [k for k in range(3) if k != d]
            for side in (0, 1):
                normal = np.zeros(3)
                normal[d] = 2 * side - 1
                for ia in range(counts[a]):
                    for ib in range(counts[b]):
                        base = lo.copy()
                        base[d] = hi[d] if side else lo[d]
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
                        normals.append(normal)
                        groups.append(group)
    return (
        np.asarray(p),
        np.asarray(normals),
        np.asarray(groups),
        np.asarray(vertices),
        np.asarray(triangles),
    )


def target_fields(c, r):
    fluid = r["fluid"]
    q = r["coordinates_dimensionless"][fluid] * c.length_m
    p = r["pressure_dimensionless"][fluid] * c.inlet_pressure_pa
    vel = r["velocity_dimensionless"][fluid] * c.inlet_pressure_pa * c.length_m / c.viscosity_pa_s
    return q, np.column_stack((p, vel, np.linalg.norm(vel, axis=1)))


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
                "continuity_max",
                "momentum_relative",
                "wall_face_error",
                "cell_velocity_replay",
                "work_relative",
                "global_flux_relative",
            )
        )
        > 1e-7
    ):
        raise ValueError("Native flow distributor evidence failed")
    x, n, g, v, t = surfaces(c)
    q, y = target_fields(c, r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz", points_m=x, normals=n, groups=g, vertices_m=v, surface_triangles=t
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle 3D staggered stationary Stokes FV",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": LIMITATIONS,
                "production_approved": False,
                "representation": "3D true native cell and staggered face fields, fluid/solid mask. Envelope facets include reservoir openings as context, not impermeable wall. No solid sentinel is a model label.",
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
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-10)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-10)
        ):
            raise ValueError("Native data/target mismatch")
        return audit(c, r)


def predicted_ledger(c, predicted):
    fluid = np.ones((c.nx, c.ny, c.nz), bool)
    if c.divider:
        fluid[c.nx // 2 :, c.ny // 3 : c.ny // 2, :] = False
    if predicted.shape != (int(fluid.sum()), 5):
        raise ValueError("Predictions must cover all native fluid cells")
    v = np.zeros((*fluid.shape, 5))
    v[fluid] = predicted
    flux = v[..., 1].sum(axis=(1, 2)) * c.height_m * c.width_m / (c.ny * c.nz)
    scale = max(float(np.max(abs(flux))), 1e-30)
    # Cell-centre axial velocity is the average of two signed face
    # velocities; slice integration equals average of the two face
    # section fluxes for this aligned domain. It does NOT check local PDE.
    local = float(np.ptp(flux) / scale)
    identity = float(np.max(abs(np.linalg.norm(predicted[:, 1:4], axis=1) - predicted[:, 4])))
    flipped = np.flip(v, axis=2).copy()
    flipped[..., 3] *= -1
    uscale = c.inlet_pressure_pa * c.length_m / c.viscosity_pa_s
    symmetry = float(
        np.sqrt(
            np.mean(
                (
                    (v[fluid] - flipped[fluid])
                    / np.array([c.inlet_pressure_pa, uscale, uscale, uscale, uscale])
                )
                ** 2
            )
        )
    )
    return {
        "section_flux_relative": local,
        "speed_identity_m_s": identity,
        "span_mirror_rms": symmetry,
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Stationary civil viscous laboratory flow distributor",
        domain="civil stationary laboratory flow",
        fields=FIELDS,
        field_scale=(0.005, 0.00001, 0.00001, 0.00001, 0.00001),
        characteristic_length_m=0.12,
        tolerance=0.1,
        geometry_params={
            "length_m": (0.11, 0.14),
            "height_m": (0.075, 0.10),
            "width_m": (0.075, 0.10),
        },
        operating_params={
            "inlet_pressure_pa": (0.003, 0.006),
            "viscosity_pa_s": (1.8, 2.4),
            "density_kg_m3": (950.0, 1050.0),
            "upper_outlet_fraction": (0.05, 0.2),
        },
        reference={
            "name": "Native true three-dimensional stationary Stokes and rectangular-duct analytical limit",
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
    c = FlowDistributorConfig()
    results = {}
    for label, k in (("coarse", 1), ("medium", 2), ("fine", 3)):
        conf = replace(c, nx=6 * k, ny=6 * k, nz=4 * k)
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        d = audit_native(folder / label / "native_fields.npz", {}, {}, q, y, config=conf)
        ref = replace(conf, divider=False, upper_outlet_fraction=0.0)
        _, _, q, y = simulate_native({}, {}, folder / (label + "_straight"), config=ref)
        d["straight_exact_flow_m3_s"] = rectangular_duct_limit(ref)
        d["straight_relative"] = audit_native(
            folder / (label + "_straight") / "native_fields.npz", {}, {}, q, y, config=ref
        )["straight_duct_relative"]
        results[label] = d
    gates = {}
    for key in (
        "inlet_volume_m3_s",
        "upper_flow_fraction",
        "dissipation_w",
        "mean_speed_m_s",
        "peak_speed_m_s",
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
