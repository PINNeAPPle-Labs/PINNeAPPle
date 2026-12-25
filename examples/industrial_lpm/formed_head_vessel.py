"""Formed-head stationary vessel native LPM labels and actual revolved geometry."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pinneapple_presets.cases.formed_head_reference import (
    LIMITATIONS,
    FormedHeadConfig,
    formed_mesh,
    pressure_load,
    solve_formed_head,
)
from pinneapple_simulation.oilfield.axisymmetric_integrity import elasticity, q4_B

CASE_NAME = "civil_formed_head_vessel"
FIELDS = {
    "radial_stress_pa": "Pa",
    "axial_stress_pa": "Pa",
    "hoop_stress_pa": "Pa",
    "meridional_shear_pa": "Pa",
    "von_mises_pa": "Pa",
    "radial_displacement_m": "m",
    "axial_displacement_m": "m",
}


def config_for(g, o):
    return FormedHeadConfig(**g, **o)


def revolve_envelope(r, folder, sectors=32):
    """Actual initial meridian inner/outer surfaces, revolved (not 3D FEA)."""
    grid = r.nodes_rz_m[r.ids]
    profile = grid[:, [0, -1], :]
    theta = 2 * np.pi * np.arange(sectors) / sectors
    rings = np.stack(
        (
            profile[:, :, 0, None] * np.cos(theta),
            profile[:, :, 0, None] * np.sin(theta),
            np.broadcast_to(profile[:, :, 1, None], (*profile.shape[:2], sectors)),
        ),
        axis=-1,
    )
    v = rings.reshape(-1, 3)
    ids = np.arange(len(v)).reshape(*profile.shape[:2], sectors)
    tri = []
    for i in range(len(profile) - 1):
        for side in range(2):
            for j in range(sectors):
                k = (j + 1) % sectors
                a, b, d, e = (
                    ids[i, side, j],
                    ids[i, side, k],
                    ids[i + 1, side, j],
                    ids[i + 1, side, k],
                )
                pair = ((a, b, e), (a, e, d))
                tri.extend(pair if side else [tuple(reversed(f)) for f in pair])
    t = np.asarray(tri, int)
    xyz = v[t]
    n = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    valid = np.linalg.norm(n, axis=1) > 1e-14
    t = t[valid]
    xyz = xyz[valid]
    n = n[valid]
    n /= np.linalg.norm(n, axis=1)[:, None]
    pts = xyz.mean(axis=1)
    np.savez_compressed(
        folder / "geometry.npz",
        vertices_m=v,
        surface_triangles=t,
        surface_points_m=pts,
        surface_normals=n,
        nodes_rz_m=r.nodes_rz_m,
        elements=r.elements,
    )
    with (folder / "surface.obj").open("w") as f:
        f.write("# Initial revolved meridional vessel; actual Q4 solve is axisymmetric\n")
        for x in v:
            f.write("v " + " ".join(map(str, x)) + "\n")
        for x in t:
            f.write("f " + " ".join(map(str, x + 1)) + "\n")
    return pts, n


def labels(r):
    rz = r.centers_rz_m
    q = np.column_stack((rz[:, 0], np.zeros(len(rz)), rz[:, 1]))
    u = r.displacement_rz_m[r.elements].mean(axis=1)
    t = np.column_stack((r.stress_pa, r.von_mises_pa, u))
    return q, t


def native_fields(g, o, folder):
    c = config_for(g, o)
    r = solve_formed_head(c)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    pts, n = revolve_envelope(r, folder)
    q, t = labels(r)
    np.savez_compressed(
        folder / "native_fields.npz",
        nodes_rz_m=r.nodes_rz_m,
        elements=r.elements,
        ids=r.ids,
        displacement_rz_m=r.displacement_rz_m,
        strain=r.strain,
        stress_pa=r.stress_pa,
        von_mises_pa=r.von_mises_pa,
        gauss_stress_pa=r.gauss_stress_pa,
        pressure_load_n=r.pressure_load_n,
        support_reaction_n=r.support_reaction_n,
        axial_pressure_by_face_n=r.axial_pressure_by_face_n,
        strain_energy_j=r.strain_energy_j,
        volume_m3=r.volume_m3,
        lpm_query_m=q,
        lpm_target=t,
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle full meridional Q4 axisymmetric linear-elastic solid vessel",
                "solver_module": "pinneapple_presets.cases.formed_head_reference",
                "scheme_version": 1,
                "configuration": asdict(c),
                "geometry": g,
                "operating": o,
                "diagnostics": r.diagnostics(),
                "limitations": LIMITATIONS,
                "query_semantics": "Initial actual meridional element centers at theta=0; center stresses and interpolated displacements, axisymmetric revolved geometry context; not 3D FEA.",
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return pts, n, q, t


def audit_native(path, g, o, query, target):
    """Independent reassemble virtual work from the actual nodal solution."""
    c = config_for(g, o)
    with np.load(path, allow_pickle=False) as f:
        a = dict(f)
    needed = (
        "nodes_rz_m",
        "elements",
        "ids",
        "displacement_rz_m",
        "strain",
        "stress_pa",
        "von_mises_pa",
        "gauss_stress_pa",
        "pressure_load_n",
        "support_reaction_n",
        "axial_pressure_by_face_n",
        "strain_energy_j",
        "volume_m3",
        "lpm_query_m",
        "lpm_target",
    )
    if any(k not in a or not np.isfinite(a[k]).all() for k in needed):
        raise ValueError("missing/nonfinite vessel evidence")
    nodes, elems, ids = formed_mesh(c)
    if (
        not np.allclose(nodes, a["nodes_rz_m"], rtol=0, atol=1e-12)
        or not np.array_equal(elems, a["elements"])
        or not np.array_equal(ids, a["ids"])
    ):
        raise ValueError("vessel geometry mismatch")
    force, axial = pressure_load(c, nodes, ids)
    if not np.allclose(
        force.reshape(-1, 2), a["pressure_load_n"], rtol=1e-12, atol=1e-8
    ) or not np.allclose(axial, a["axial_pressure_by_face_n"], rtol=1e-12, atol=1e-8):
        raise ValueError("vessel pressure traction mismatch")
    u = a["displacement_rz_m"]
    D = elasticity(c)
    coords = nodes[elems]
    dof = np.stack((2 * elems, 2 * elems + 1), axis=-1).reshape(-1, 8)
    ue = u[elems].reshape(-1, 8)
    B, _, _ = q4_B(coords, 0.0, 0.0)
    strain = np.einsum("eai,ei->ea", B, ue)
    sigma = strain @ D.T
    rr, zz, hh, rz = sigma.T
    vm = np.sqrt(0.5 * ((rr - zz) ** 2 + (zz - hh) ** 2 + (hh - rr) ** 2) + 3 * rz * rz)
    if not all(
        np.allclose(x, y, rtol=1e-9, atol=1e-5)
        for x, y in ((strain, a["strain"]), (sigma, a["stress_pa"]), (vm, a["von_mises_pa"]))
    ):
        raise ValueError("vessel constitutive/strain mismatch")
    internal = np.zeros(2 * len(nodes))
    energy = 0.0
    volume = 0.0
    gauss = []
    for xi in (-1 / np.sqrt(3), 1 / np.sqrt(3)):
        for eta in (-1 / np.sqrt(3), 1 / np.sqrt(3)):
            B, w, _ = q4_B(coords, xi, eta)
            ep = np.einsum("eai,ei->ea", B, ue)
            sig = ep @ D.T
            gauss.append(sig)
            internal += np.bincount(
                dof.ravel(),
                weights=np.einsum("eai,ea,e->ei", B, sig, w).ravel(),
                minlength=len(internal),
            )
            energy += float(0.5 * np.einsum("ea,ea,e->", ep, sig, w))
            volume += float(w.sum())
    if not np.allclose(np.stack(gauss, axis=1), a["gauss_stress_pa"], rtol=1e-9, atol=1e-5):
        raise ValueError("vessel Gauss stress mismatch")
    if not np.isclose(energy, a["strain_energy_j"], rtol=1e-10, atol=1e-8) or not np.isclose(
        volume, a["volume_m3"], rtol=1e-12
    ):
        raise ValueError("vessel strain energy or volume mismatch")
    mid = c.head_cells + c.shell_cells // 2
    fixed = np.unique(np.r_[2 * ids[0], 2 * ids[-1], 2 * ids[mid] + 1])
    free = np.setdiff1d(np.arange(len(internal)), fixed)
    if np.max(np.abs(u.ravel()[fixed])) > 1e-12:
        raise ValueError("vessel symmetry/axis datum mismatch")
    resid = internal - force
    scale = max(1, np.abs(force).max(), np.abs(internal).max())
    err = float(np.abs(resid[free]).max() / scale)
    if np.max(np.abs(resid - a["support_reaction_n"].ravel())) / scale > 1e-7 or err > 1e-7:
        raise ValueError("vessel equilibrium mismatch")
    q = np.column_stack(
        (coords.mean(axis=1)[:, 0], np.zeros(len(elems)), coords.mean(axis=1)[:, 1])
    )
    t = np.column_stack((sigma, vm, u[elems].mean(axis=1)))
    if not all(
        np.allclose(x, y, rtol=1e-6, atol=1e-6)
        for x, y in ((q, query), (t, target), (q, a["lpm_query_m"]), (t, a["lpm_target"]))
    ):
        raise ValueError("vessel target alignment mismatch")
    return err


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Stationary civil formed-head vessel",
        domain="civil structural research",
        fields=FIELDS,
        field_scale=(2e7, 2e7, 2e7, 2e7, 2e7, 1e-4, 1e-4),
        characteristic_length_m=6.0,
        geometry_params={
            "radius_m": (0.65, 0.85),
            "shell_length_m": (4.0, 5.0),
            "thickness_m": (0.018, 0.027),
            "head_depth_ratio": (0.5, 1.0),
        },
        operating_params={
            "prescribed_pressure_pa": (1e5, 3e5),
            "young_pa": (185e9, 210e9),
            "poisson": (0.27, 0.32),
        },
        tolerance=0.15,
        reference={
            "name": "PINNeAPPle full formed-head axisymmetric solid Q4",
            "implements": "solver",
            "provenance": "Actual consistent pressure traction, axisymmetric Q4 elasticity, independent virtual-work replay and closed-end Lamé benchmark.",
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("unsafe native label")
        pts, n, q, t = native_fields(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        return pp.lpm.case(spec, points=pts, normals=n, query=q, target=t)

    return p, simulate
