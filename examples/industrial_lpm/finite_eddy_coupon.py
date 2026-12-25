"""Native finite coupon axisymmetric electromagnetic LPM (civil lab inspection)."""

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.finite_eddy_coupon import (
    LIMITATIONS,
    EddyCouponConfig,
    audit,
    mesh,
    solve,
)

CASE_NAME = "civil_finite_eddy_coupon"
FIELDS = {
    "a_phi_real_wb_m": "Wb/m",
    "a_phi_imag_wb_m": "Wb/m",
    "j_phi_real_a_m2": "A/m2",
    "j_phi_imag_a_m2": "A/m2",
    "joule_density_w_m3": "W/m3",
}


def config_for(g, o):
    return EddyCouponConfig(**g, **o)


def geometry(c, nphi=40):
    """Full revolved actual coupon surfaces and source coil annulus.

    Native field is axisymmetric, not a full 3D vector solve; 3D geometry
    is a faithful revolution of the initial r-z section.
    """
    points = []
    normals = []
    faces = []
    groups = []
    phi = np.arange(nphi) * 2 * np.pi / nphi

    def patch(radii, levels, normal_r, normal_z, group):
        # radii and levels are paired points of the cross-section generator.
        off = len(points)
        for r, z in zip(radii, levels, strict=True):
            points.extend(np.column_stack((r * np.cos(phi), r * np.sin(phi), np.full(nphi, z))))
            normals.extend(
                np.column_stack(
                    (normal_r * np.cos(phi), normal_r * np.sin(phi), np.full(nphi, normal_z))
                )
            )
            groups.extend([group] * nphi)
        for i in range(len(radii) - 1):
            for j in range(nphi):
                a = off + i * nphi + j
                b = off + i * nphi + (j + 1) % nphi
                faces.extend(((a, b, b + nphi), (a, b + nphi, a + nphi)))

    R = c.coupon_radius_m
    h = c.thickness_m
    d = c.recess_depth_fraction * h
    rr = c.recess_radius_m
    patch([0, R], [0, 0], 0, 1, 0)
    patch([R, R], [-h, 0], 1, 0, 0)
    if d > 0:
        patch([rr, R], [-h, -h], 0, -1, 0)
        patch([rr, rr], [-h, -h + d], -1, 0, 0)
        patch([0, rr], [-h + d, -h + d], 0, -1, 0)
    else:
        patch([0, R], [-h, -h], 0, -1, 0)
    a, b = c.coil_inner_m, c.coil_outer_m
    z = c.lift_off_m
    top = z + c.coil_height_m
    patch([a, b], [z, z], 0, -1, 1)
    patch([a, b], [top, top], 0, 1, 1)
    patch([a, a], [z, top], -1, 0, 1)
    patch([b, b], [z, top], 1, 0, 1)
    packed = np.column_stack((points, normals, groups))
    packed[np.abs(packed) < 1e-15] = 0.0
    data, inverse = np.unique(packed, axis=0, return_inverse=True)
    p, n = data[:, :3], data[:, 3:6]
    tri = inverse[np.asarray(faces)]
    edges = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
    valid = np.linalg.norm(edges, axis=1) > 1e-18
    tri = tri[valid]
    wrong = np.sum(edges[valid] * n[tri[:, 0]], axis=1) < 0
    tri[wrong] = tri[wrong][:, [0, 2, 1]]
    return p, n, tri, data[:, 6].astype(int)


def targets(r):
    re, ze = r["r_edges_m"], r["z_edges_m"]
    rr, zz = np.meshgrid((re[:-1] + re[1:]) / 2, (ze[:-1] + ze[1:]) / 2, indexing="ij")
    mask = r["metal_mask"]
    q = np.column_stack((rr[mask], np.zeros(mask.sum()), zz[mask]))
    A = r["potential_wb_m"][mask]
    J = r["eddy_current_a_m2"][mask]
    y = np.column_stack((A.real, A.imag, J.real, J.imag, r["joule_density_w_m3"][mask]))
    return q, y


def simulate_native(g, o, folder, *, config=None):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    p, n, tri, groups = geometry(c)
    q, y = targets(r)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        vertices_m=p,
        surface_triangles=tri,
        groups=groups,
    )
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle axisymmetric complex azimuthal MQS finite volumes with same-mesh intact and air references",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": LIMITATIONS,
                "query_semantics": "Initial metal r-z cell centres at one meridian; phasor Aphi and Jphi and average Joule density. Full 3D rendering is revolved axisymmetry, not nonaxisymmetric solve.",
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
        r = {k: a[k] for k in a.files if k not in ("target", "query_m")}
        q2, y = targets(r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-9)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-9)
        ):
            raise ValueError("Native coupon label/query mismatch")
        return audit(c, r)


def predicted_ledger(c, q, predicted):
    re, ze, metal, coil, sigma, J, vol = mesh(c)
    rr, zz = np.meshgrid((re[:-1] + re[1:]) / 2, (ze[:-1] + ze[1:]) / 2, indexing="ij")
    q2 = np.column_stack((rr[metal], np.zeros(metal.sum()), zz[metal]))
    if not np.allclose(q, q2, rtol=1e-6, atol=1e-9):
        raise ValueError("Predicted coupon query mismatch")
    A = predicted[:, 0] + 1j * predicted[:, 1]
    j = predicted[:, 2] + 1j * predicted[:, 3]
    power = predicted[:, 4]
    ref_j = -1j * 2 * np.pi * c.frequency_hz * c.conductivity_s_m * A
    ref_p = 0.5 * abs(j) ** 2 / c.conductivity_s_m
    return {
        "current_constitutive_relative": float(
            np.linalg.norm(j - ref_j) / max(np.linalg.norm(ref_j), 1e-30)
        ),
        "joule_constitutive_relative": float(
            np.linalg.norm(power - ref_p) / max(np.linalg.norm(ref_p), 1e-30)
        ),
        "joule_power_w": float(np.sum(power * vol[metal])),
        "joule_nonnegative_violation": float(max(0.0, -power.min())),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil finite circular metal coupon eddy-current inspection",
        domain="civil laboratory nondestructive testing",
        fields=FIELDS,
        field_scale=(1e-6, 1e-6, 1e6, 1e6, 2e4),
        characteristic_length_m=0.015,
        tolerance=0.15,
        geometry_params={
            "coupon_radius_m": (0.013, 0.017),
            "thickness_m": (0.0017, 0.0025),
            "recess_radius_m": (0.0025, 0.0038),
            "recess_depth_fraction": (0.15, 0.35),
            "coil_inner_m": (0.0018, 0.0022),
            "coil_outer_m": (0.0037, 0.0043),
            "lift_off_m": (0.0004, 0.0008),
            "coil_height_m": (0.0015, 0.0021),
        },
        operating_params={"frequency_hz": (6500.0, 15000.0), "conductivity_s_m": (14e6, 23e6)},
        reference={
            "name": "Finite coupon MQS FV and paired intact nonmagnetic reference",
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
