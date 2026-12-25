"""Native refined civilian servo magnetostatic LPM, full field evidence archived."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.servo_magnetic_refined import (
    LIMITATIONS,
    ServoMagneticConfig,
    audit,
    solve,
    virtual_work,
    wire_limit,
)

CASE_NAME = "civil_spm_servo_magnetic"
FIELDS = {
    "flux_x_t": "T",
    "flux_y_t": "T",
    "flux_magnitude_t": "T",
    "torque_nm": "N m",
    "active_copper_loss_w": "W",
}


def config_for(g, o):
    return ServoMagneticConfig(**g, **o)


def geometry(r):
    # Native material-interface line midpoints in the 2D motor cross-section. Deterministic stride.
    tris = r["triangles"]
    region = r["region"]
    edges = np.concatenate((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]), axis=0)
    labels = np.tile(region, 3)
    edges = np.sort(edges, axis=1)
    order = np.lexsort(edges.T)
    edges = edges[order]
    labels = labels[order]
    same = np.all(edges[:-1] == edges[1:], axis=1)
    keep = np.ones(len(edges), bool)
    duplicate = np.flatnonzero(same)
    keep[duplicate + 1] = False
    keep[duplicate[labels[duplicate] == labels[duplicate + 1]]] = False
    chosen = edges[keep]
    xy = r["points_m"][chosen]
    v = xy[:, 1] - xy[:, 0]
    norm = np.column_stack((v[:, 1], -v[:, 0]))
    norm /= np.linalg.norm(norm, axis=1)[:, None]
    p = xy.mean(axis=1)
    n = np.column_stack((norm, np.zeros(len(norm))))
    p = np.column_stack((p, np.zeros(len(p))))
    # All real interface edges archived, 512-point maximum deterministic context before any fit.
    choose = np.unique(np.linspace(0, len(p) - 1, min(512, len(p)), dtype=int))
    return p[choose], n[choose], chosen


def targets(r):
    region = r["region"]
    # Eight material categories, deterministic <=150 actual triangles each.
    classes = np.minimum(region, 7)
    classes[(region >= 6) & (region <= 9)] = 6
    classes[region >= 10] = 7
    subset = []
    for k in range(8):
        ix = np.flatnonzero(classes == k)
        if len(ix):
            subset.extend(ix[np.linspace(0, len(ix) - 1, min(150, len(ix)), dtype=int)])
    subset = np.asarray(subset, int)
    xy = r["points_m"][r["triangles"][subset]].mean(axis=1)
    q = np.column_stack((xy, np.zeros(len(xy))))
    B = r["flux_t"][subset]
    y = np.column_stack(
        (
            B,
            np.linalg.norm(B, axis=1),
            np.full(len(q), float(r["torque_nm"])),
            np.full(len(q), float(r["active_copper_loss_w"])),
        )
    )
    return q, y, subset


def simulate_native(g, o, folder, *, config=None):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    p, n, edges = geometry(r)
    q, y, subset = targets(r)
    np.savez_compressed(
        folder / "native_fields.npz", **r, query_m=q, target=y, query_triangle_index=subset
    )
    xyz = np.column_stack((r["points_m"], np.zeros(len(r["points_m"]))))
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        vertices_m=xyz,
        surface_triangles=r["triangles"],
        interface_edges=edges,
        element_region=r["region"],
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle nonlinear P1 moving-band refined civil SPM machine",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": LIMITATIONS,
                "production_approved": False,
                "representation": "Full native mesh, A, B, J, reluctivity and no-load potential archived. Predeclared deterministic <=150 triangle-centres per each of eight material categories for LPM targets, sample-weighted metrics not volume-weighted. Torque and copper loss are global scalar targets.",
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
        r = {k: a[k] for k in a.files if k not in ("target", "query_m", "query_triangle_index")}
        q2, y, idx = targets(r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.array_equal(a["query_triangle_index"], idx)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-6)
        ):
            raise ValueError("native magnetic fields or query mismatch")
        return audit(c, r)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil industrial surface-PM servo nonlinear magnetic cross-section",
        domain="civil industrial electric servo magnetostatics",
        fields=FIELDS,
        field_scale=(1.5, 1.5, 1.5, 10.0, 30.0),
        characteristic_length_m=0.08,
        tolerance=0.10,
        geometry_params={
            "rotor_radius_m": (0.037, 0.043),
            "shaft_radius_m": (0.010, 0.013),
            "magnet_thickness_m": (0.003, 0.005),
            "airgap_m": (0.00085, 0.0012),
            "slot_depth_m": (0.013, 0.016),
            "stator_outer_radius_m": (0.078, 0.085),
            "stack_length_m": (0.04, 0.06),
        },
        operating_params={
            "remanence_293k_t": (1.08, 1.25),
            "magnet_temperature_k": (303.0, 343.0),
            "copper_temperature_k": (313.0, 363.0),
            "fill_factor": (0.40, 0.50),
            "phase_current_peak_a": (8.0, 15.0),
            "rotor_angle_rad": (0.015, 0.09),
            "current_advance_rad": (-0.1, 0.1),
        },
        reference={
            "name": "Native nonlinear P1 moving-band civil SPM with independent magnetic energy and torque replay",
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
    c = ServoMagneticConfig()
    configs = {
        label: replace(c, n_theta=n, radial_refinement=ref)
        for n, ref, label in ((192, 1, "coarse"), (384, 2, "medium"), (576, 3, "fine"))
    }
    configs.update(
        {f"angle_{i}": replace(c, rotor_angle_rad=theta) for i, theta in enumerate((0.0, 0.08))}
    )
    results = {}
    for label, conf in configs.items():
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        d = audit_native(folder / label / "native_fields.npz", {}, {}, q, y, config=conf)
        if label in ("coarse", "medium", "fine"):
            d["wire_limit_potential_relative"] = wire_limit(
                {"coarse": 32, "medium": 64, "fine": 128}[label]
            )
        results[label] = d
        (folder / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    # Independent virtual work at fixed instantaneous currents on two practical resolutions.
    for label in ("coarse", "medium"):
        results[label]["virtual_work"] = virtual_work(configs[label])
        (folder / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    return results
