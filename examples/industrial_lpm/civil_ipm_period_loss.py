"""Full-period native civilian road-EV IPM LPM adapter."""

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_ipm_period_loss import (
    LIMITATIONS,
    CivilIPMConfig,
    audit,
    solve,
)

CASE_NAME = "civil_ipm_period_loss"
FIELDS = {
    "flux_x_t": "T",
    "flux_y_t": "T",
    "flux_magnitude_t": "T",
    "mean_torque_nm": "N m",
    "psi_d_wb": "Wb",
    "psi_q_wb": "Wb",
    "active_copper_loss_w": "W",
    "stator_fundamental_iron_loss_w": "W",
}


def config_for(g, o):
    # Deliberately modest full electrical-period training reference, native
    # base mesh retained at 480; 24/60 angular sensitivity is separate.
    return CivilIPMConfig(**g, **o, n_positions=12)


def geometry(r):
    tris = r["triangles"]
    region = r["region"]
    edges = np.sort(np.concatenate((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]])), axis=1)
    labels = np.tile(region, 3)
    order = np.lexsort(edges.T)
    edges = edges[order]
    labels = labels[order]
    same = np.all(edges[:-1] == edges[1:], axis=1)
    keep = np.ones(len(edges), bool)
    dup = np.flatnonzero(same)
    keep[dup + 1] = False
    keep[dup[labels[dup] == labels[dup + 1]]] = False
    edges = edges[keep]
    xy = r["points_m"][edges]
    v = xy[:, 1] - xy[:, 0]
    normal = np.column_stack((v[:, 1], -v[:, 0]))
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    p = np.column_stack((xy.mean(1), np.zeros(len(xy))))
    n = np.column_stack((normal, np.zeros(len(normal))))
    select = np.unique(np.linspace(0, len(p) - 1, min(512, len(p)), dtype=int))
    return p[select], n[select], edges


def targets(r):
    # Existing fixed 48-slot/8-pole topology: six ordinary material groups,
    # eight magnet-region IDs, then winding slot IDs. Retain all native
    # mesh/angle fields; deterministic stratified sample is geometry only.
    region = r["region"]
    classes = np.minimum(region, 7)
    classes[(region >= 6) & (region < 14)] = 6
    classes[region >= 14] = 7
    subset = []
    for k in range(8):
        ix = np.flatnonzero(classes == k)
        if len(ix):
            subset.extend(ix[np.linspace(0, len(ix) - 1, min(150, len(ix)), dtype=int)])
    subset = np.asarray(subset, int)
    xy = r["points_m"][r["triangles"][subset]].mean(axis=1)
    q = np.column_stack((xy, np.zeros(len(xy))))
    B = r["flux_history_t"][0, subset]
    dq = r["dq_flux_wb"].mean(axis=0)
    y = np.column_stack(
        (
            B,
            np.linalg.norm(B, axis=1),
            np.full(len(q), r["torque_nm"].mean()),
            np.full(len(q), dq[0]),
            np.full(len(q), dq[1]),
            np.full(len(q), r["copper_loss_w"].mean()),
            np.full(len(q), r["iron_fundamental_loss_w"][0, 0]),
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
                "solver": "Existing PINNeAPPle conformal nonlinear P1 moving-band IPMMachine with full electrical-period and fixed-current coenergy histories",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": LIMITATIONS,
                "production_approved": False,
                "representation": "Native full angle A and B, no-load and virtual work A fields. LPM geometry-only sampled initial triangle-centres; B at first rotor angle, torque/flux/loss global scalars repeated, not local densities. Sample-weighted accuracy.",
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return p, n, q, y


def audit_native(path, g, o, q, target, *, config=None):
    c = config_for(g, o) if config is None else config
    with np.load(path, allow_pickle=False) as z:
        r = {k: z[k] for k in z.files if k not in ("target", "query_m", "query_triangle_index")}
        q2, y, idx = targets(r)
        if (
            not np.array_equal(z["query_m"], q2)
            or not np.array_equal(z["target"], y)
            or not np.array_equal(z["query_triangle_index"], idx)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-9)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-7)
        ):
            raise ValueError("Native IPM query/field mismatch")
        return audit(c, r)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil road EV nonlinear V-magnet IPM full-period reference",
        domain="civil road electric vehicle motor research",
        fields=FIELDS,
        field_scale=(1.5, 1.5, 1.5, 150.0, 0.15, 0.15, 500.0, 300.0),
        characteristic_length_m=0.14,
        tolerance=0.15,
        geometry_params={
            "airgap_m": (0.00065, 0.0009),
            "magnet_width_m": (0.0186, 0.0192),
            "magnet_thickness_m": (0.0063, 0.0067),
            "stack_length_m": (0.075, 0.09),
        },
        operating_params={
            "magnet_temperature_c": (35.0, 75.0),
            "copper_temperature_c": (45.0, 85.0),
            "fill_factor": (0.40, 0.50),
            "phase_current_peak_a": (75.0, 120.0),
            "current_angle_deg": (25.0, 45.0),
            "rpm": (1350.0, 2250.0),
        },
        reference={
            "name": "Existing native nonlinear conforming IPM with independent period work/loss replay",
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
