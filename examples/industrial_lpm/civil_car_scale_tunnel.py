"""Stationary civilian passenger-car model: actual voxel surfaces and native 3D LPM."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_car_scale_tunnel import (
    LIMITATIONS,
    CarScaleTunnelConfig,
    audit,
    geometry,
    solve,
    voxel_volume_reference,
)
from pinneapple_simulation.numerical_solvers.civil_stationary_flow_distributor import (
    audit as duct_audit,
)
from pinneapple_simulation.numerical_solvers.civil_stationary_flow_distributor import (
    solve as duct_solve,
)

CASE_NAME = "civil_car_scale_tunnel"
FIELDS = {
    "pressure_pa": "Pa",
    "velocity_x_m_s": "m/s",
    "velocity_y_m_s": "m/s",
    "velocity_z_m_s": "m/s",
    "speed_m_s": "m/s",
}


def config_for(g, o):
    return CarScaleTunnelConfig(**g, **o)


def surfaces(c, ids):
    dims = np.array(ids.shape)
    size = np.array([c.tunnel_length_m, c.tunnel_width_m, c.tunnel_height_m])
    h = size / dims
    vertices = []
    triangles = []
    points = []
    normals = []
    groups = []

    def face(base, d, sign, group):
        a, b = [j for j in range(3) if j != d]
        n = np.zeros(3)
        n[d] = sign
        corners = np.tile(base, (4, 1))
        corners[[1, 2], a] += h[a]
        corners[[2, 3], b] += h[b]
        i = len(vertices)
        vertices.extend(corners)
        if np.dot(np.cross(corners[1] - corners[0], corners[2] - corners[0]), n) > 0:
            triangles.extend([(i, i + 1, i + 2), (i, i + 2, i + 3)])
        else:
            triangles.extend([(i, i + 2, i + 1), (i, i + 3, i + 2)])
        points.append(corners.mean(axis=0))
        normals.append(n)
        groups.append(group)

    # True staircase surface corresponding exactly to native cells.
    for j in zip(*np.where(ids > 0), strict=True):
        for d in range(3):
            for sign in (-1, 1):
                neighbor = np.asarray(j).copy()
                neighbor[d] += sign
                inside = np.all(neighbor >= 0) and np.all(neighbor < dims)
                if inside and ids[tuple(neighbor)] > 0:
                    continue
                base = np.asarray(j) * h
                base[d] += h[d] if sign > 0 else 0.0
                face(base, d, sign, int(ids[j]))
    # Chamber outer surface context, includes pressure-traction openings.
    for d in range(3):
        a, b = [j for j in range(3) if j != d]
        for sign in (-1, 1):
            for ia in range(dims[a]):
                for ib in range(dims[b]):
                    base = np.zeros(3)
                    base[d] = size[d] if sign > 0 else 0.0
                    base[a] = ia * h[a]
                    base[b] = ib * h[b]
                    face(base, d, sign, 0)
    return (
        np.asarray(points),
        np.asarray(normals),
        np.asarray(groups),
        np.asarray(vertices),
        np.asarray(triangles),
    )


def targets(c, r):
    f = r["fluid"]
    q = r["coordinates_dimensionless"][f] * c.tunnel_length_m
    p = r["pressure_dimensionless"][f] * c.inlet_pressure_pa
    vel = (
        r["velocity_dimensionless"][f] * c.inlet_pressure_pa * c.tunnel_length_m / c.viscosity_pa_s
    )
    return q, np.column_stack((p, vel, np.linalg.norm(vel, axis=1)))


def simulate_native(g, o, folder, *, config=None, study=False):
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
        raise ValueError("Native Stokes conservation failed")
    if not study and min(d["body_voxels"], d["cabin_voxels"], *d["wheel_voxels"]) < 1:
        raise ValueError("Native training grid failed to resolve all declared model parts")
    p, n, g, v, t = surfaces(c, r["car_part_id"])
    q, y = targets(c, r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz", points_m=p, normals=n, groups=g, vertices_m=v, surface_triangles=t
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle stationary 3D staggered Stokes finite volume",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": LIMITATIONS,
                "production_approved": False,
                "representation": "Explicit native voxel body/cabin/four static wheels; exact exposed staircase facets; chamber opening facets only geometric context. Query all fluid cells; no solid sentinel labels. True 3D face velocities and pressure. No drag force.",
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
        r = {k: a[k] for k in a.files if k not in ("query_m", "target")}
        q2, y = targets(c, r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-9)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-10)
        ):
            raise ValueError("Native car geometry/data mismatch")
        return audit(c, r)


def predicted_ledger(c, predicted):
    fluid = geometry(c) == 0
    if predicted.shape != (int(fluid.sum()), 5):
        raise ValueError("Prediction does not cover complete native fluid grid")
    field = np.zeros((*fluid.shape, 5))
    field[fluid] = predicted
    flux = field[..., 1].sum(axis=(1, 2)) * c.tunnel_width_m * c.tunnel_height_m / (c.ny * c.nz)
    section = float(np.ptp(flux) / max(np.max(abs(flux)), 1e-30))
    mirror = np.flip(field, axis=1).copy()
    mirror[..., 2] *= -1
    vel_scale = c.inlet_pressure_pa * c.tunnel_length_m / c.viscosity_pa_s
    scales = np.array([c.inlet_pressure_pa, vel_scale, vel_scale, vel_scale, vel_scale])
    symmetry = float(np.sqrt(np.mean(((field[fluid] - mirror[fluid]) / scales) ** 2)))
    identity = float(np.max(abs(np.linalg.norm(predicted[:, 1:4], axis=1) - predicted[:, 4])))
    return {
        "section_flux_relative": section,
        "lateral_symmetry_rms": symmetry,
        "speed_identity_m_s": identity,
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil passenger-car stationary scale model viscous tunnel",
        domain="civil stationary laboratory automotive specimen",
        fields=FIELDS,
        field_scale=(0.001, 0.00001, 0.00001, 0.00001, 0.00001),
        characteristic_length_m=0.36,
        tolerance=0.1,
        geometry_params={
            "tunnel_length_m": (0.35, 0.37),
            "car_length_m": (0.17, 0.19),
            "car_width_m": (0.086, 0.100),
            "car_height_m": (0.071, 0.080),
        },
        operating_params={
            "inlet_pressure_pa": (0.0006, 0.0012),
            "viscosity_pa_s": (1.8, 2.3),
            "density_kg_m3": (950.0, 1050.0),
        },
        reference={
            "name": "True 3D stationary Stokes with car voxel mask and independent empty-duct analytical limit",
            "implements": "solver",
            "provenance": LIMITATIONS,
            "licence": "Apache-2.0",
        },
    )

    mesh_groups = {}

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("Unsafe native label")
        x, n, q, y = simulate_native(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        key = tuple(sorted(spec.geometry.items()))
        hash_key = hashlib.sha256(
            np.ascontiguousarray(x, dtype=np.float32).tobytes()
            + np.ascontiguousarray(n, dtype=np.float32).tobytes()
        ).hexdigest()
        prior = mesh_groups.setdefault(hash_key, key)
        if prior != key:
            raise ValueError("Distinct nominal groups share the same actual voxel surface")
        return pp.lpm.case(spec, points=x, normals=n, query=q, target=y)

    return p, simulate


def run_convergence(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = CarScaleTunnelConfig()
    vol_ref = voxel_volume_reference(c)
    results = {}
    for label, nx, ny, nz in (("coarse", 12, 12, 8), ("medium", 18, 12, 12), ("fine", 24, 18, 16)):
        conf = replace(c, nx=nx, ny=ny, nz=nz)
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf, study=True)
        d = audit_native(folder / label / "native_fields.npz", {}, {}, q, y, config=conf)
        # Independent no-obstacle rectangular-duct comparison on identical grid.
        ref = duct_solve(conf.base())
        d0 = duct_audit(conf.base(), ref)
        empty = folder / (label + "_empty")
        empty.mkdir()
        np.savez_compressed(empty / "native_fields.npz", **ref)
        (empty / "provenance.json").write_text(
            json.dumps(
                {"configuration": asdict(conf.base()), "diagnostics": d0}, indent=2, allow_nan=False
            )
            + "\n"
        )
        d["empty_duct_relative"] = d0["straight_duct_relative"]
        d["geometric_volume_sampling_ref_m3"] = vol_ref
        d["geometric_volume_relative"] = abs(d["voxel_solid_volume_m3"] - vol_ref) / vol_ref
        results[label] = d
    gates = {}
    for key in (
        "inlet_volume_m3_s",
        "dissipation_w",
        "mean_speed_m_s",
        "peak_speed_m_s",
        "voxel_solid_volume_m3",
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
