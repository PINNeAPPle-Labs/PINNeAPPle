"""Native stationary civil hollow building coupon campaign, separate from legacy aviation preset."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_building_box import (
    LIMITATIONS,
    BuildingBoxConfig,
    audit,
    beam_limit,
    setup,
    solve,
)
from pinneapple_simulation.numerical_solvers.solid_fem import von_mises

CASE_NAME = "civil_stationary_building_box"
FIELDS = {
    "ux_m": "m",
    "uy_m": "m",
    "uz_m": "m",
    "displacement_m": "m",
    "von_mises_pa": "Pa",
}


def config_for(g, o):
    return BuildingBoxConfig(**g, **o)


def geometry(r):
    nodes = r["nodes_m"]
    quads = r["surface_quads"]
    p = nodes[quads]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None]
    tri = np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    return p.mean(axis=1), n, nodes, tri


def targets(r):
    u = r["displacement_m"]
    return r["nodes_m"], np.column_stack([u, np.linalg.norm(u, axis=1), von_mises(r["stress_pa"])])


def simulate_native(g, o, folder, *, config=None):
    c = config if config is not None else config_for(g, o)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    p, n, v, t = geometry(r)
    q, y = targets(r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        vertices_m=v,
        surface_triangles=t,
        groups=np.zeros(len(p), dtype=int),
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle SolidFEM incompatible-mode 3D hexahedron",
                "configuration": asdict(c),
                "diagnostics": d,
                "analytic_limit": beam_limit(c),
                "scope": LIMITATIONS,
                "production_approved": False,
                "query_semantics": "All actual material nodes (no labels in hollow interior); actual external/inner-wall boundary quadrilaterals; extrapolated nodal stress, not local convergence at clamp.",
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return p, n, q, y


def audit_native(path, g, o, q, target, *, config=None):
    c = config if config is not None else config_for(g, o)
    with np.load(path, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files if k not in ("query_m", "target")}
        q2, y = targets(r)
        if not np.array_equal(a["query_m"], q2) or not np.array_equal(a["target"], y):
            raise ValueError("native query/target mismatch")
        if not np.allclose(q, q2, rtol=1e-6, atol=1e-8) or not np.allclose(
            target, y, rtol=1e-6, atol=1e-9
        ):
            raise ValueError("native dataset mismatch")
        return audit(c, r)


def predicted_gates(c, query, pred):
    fem = setup(c)
    g = fem.mesh
    if not np.allclose(query, g.nodes, rtol=1e-6, atol=1e-8) or pred.shape != (len(g.nodes), 5):
        raise ValueError("incomplete stationary coupon query")
    u = pred[:, :3]
    fixed = np.isclose(g.nodes[:, 0], 0)
    # Project unmodified prediction through the native stiffness operator,
    # never adjust the predicted field to impose the clamp or equilibrium.
    ke, *_ = fem._element_matrices()
    eu = u[g.elements].reshape(-1, 24)
    fe = np.einsum("mij,mj->mi", ke, eu).reshape(-1, 8, 3)
    assembled = np.zeros_like(u)
    np.add.at(assembled, g.elements, fe)
    rr = assembled - fem._f.reshape(-1, 3)
    ref = beam_limit(c)
    return {
        "clamp_relative": float(np.max(np.linalg.norm(u[fixed], axis=1)) / ref["tip_deflection_m"]),
        "weak_force_relative": float(np.linalg.norm(rr[~fixed]) / ref["reaction_n"]),
        "magnitude_relative": float(
            np.max(abs(np.linalg.norm(u, axis=1) - pred[:, 3])) / ref["tip_deflection_m"]
        ),
        "negative_vm_pa": float(max(0.0, -pred[:, 4].min())),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil stationary hollow building structural coupon",
        domain="civil building-material laboratory",
        fields=FIELDS,
        field_scale=(0.0001, 0.00002, 0.0004, 0.0004, 3e6),
        characteristic_length_m=1.6,
        tolerance=0.10,
        geometry_params={
            "length_m": (1.4, 1.8),
            "width_m": (0.10, 0.14),
            "height_m": (0.14, 0.18),
            "wall_m": (0.007, 0.010),
        },
        operating_params={
            "young_pa": (65e9, 75e9),
            "poisson": (0.27, 0.33),
            "distributed_load_n_m": (200.0, 450.0),
        },
        reference={
            "name": "Actual 3D incompatible-mode solid FEM and analytical slender beam limit",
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
    d = {}
    c = BuildingBoxConfig()
    for label, n, w, m in (("coarse", 6, 1, 2), ("medium", 12, 1, 4), ("fine", 24, 2, 8)):
        conf = replace(c, longitudinal=n, wall_cells=w, web_cells=m)
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        d[label] = audit_native(folder / label / "native_fields.npz", {}, {}, q, y, config=conf)
        d[label]["elements"] = int(n * ((2 * w + m) ** 2 - m * m))
        d[label]["nodes"] = len(q)
    changes = {}
    for k in ("tip_deflection_m", "strain_energy_j", "peak_vm_pa"):
        rel = abs(d["medium"][k] - d["fine"][k]) / max(abs(d["fine"][k]), 1e-30)
        changes[k] = {"medium_fine_relative": rel, "threshold": 0.03, "passed": bool(rel <= 0.03)}
    # Separate slenderness limit, same section and small prescribed load.
    slender = replace(c, length_m=3.2, distributed_load_n_m=15.0, longitudinal=24)
    _, _, q, y = simulate_native({}, {}, folder / "slender_analytic", config=slender)
    analytic = audit_native(
        folder / "slender_analytic" / "native_fields.npz", {}, {}, q, y, config=slender
    )
    result = {
        "resolutions": d,
        "sensitivity": changes,
        "slender_limit": analytic,
        "scope": LIMITATIONS,
    }
    (folder / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
