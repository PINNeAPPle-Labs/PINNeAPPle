"""Visible glass microrod near-field optical reference and grouped LPM."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.visible_glass_microrod import (
    VisibleGlassRod,
    audit,
    solve,
)

CASE_NAME = "visible_glass_microrod"
FIELDS = {
    "electric_real_normalized": "dimensionless",
    "electric_imag_normalized": "dimensionless",
    "intensity_normalized": "dimensionless",
}


def config_for(g, o):
    return VisibleGlassRod(**g, **o)


def geometry(c, r):
    # Actual fitted glass interface only; computational outer circle is not
    # a material object. Optical quantities are normalized to incident amplitude.
    p = r["points_waves"][r["interface_nodes"]]
    n = p / np.linalg.norm(p, axis=1)[:, None]
    return np.column_stack((p * c.wavelength_m, np.zeros(len(p)))), np.column_stack(
        (n, np.zeros(len(p)))
    )


def targets(c, r):
    z = r["query_total_field"]
    q = np.column_stack((r["query_waves"] * c.wavelength_m, np.zeros(len(z))))
    return q, np.column_stack((z.real, z.imag, abs(z) ** 2))


def native_check(c, d):
    if (
        max(
            d[k]
            for k in (
                "weak_residual_relative",
                "robin_imaginary_identity_relative",
                "exact_dirichlet_error",
                "polygon_area_relative",
                "analytical_truncation_relative",
                "analytic_robin_trace_refinement_relative",
            )
        )
        > 1e-8
    ):
        raise ValueError(f"Optical native numerical consistency failed: {d}")
    if c.boundary != "exact_dirichlet" and d["total_boundary_net_flux_normalized"] > 0.02:
        raise ValueError(f"Lossless optical net-flux screen failed: {d}")


def simulate_native(g, o, folder, *, config=None, archival_study=False):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    rejected = None
    try:
        native_check(c, d)
    except ValueError as exc:
        if not archival_study:
            raise
        rejected = str(exc)
    x, n = geometry(c, r)
    q, y = targets(c, r)
    np.savez_compressed(folder / "native_fields.npz", **r, query=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=x,
        normals=n,
        groups=np.zeros(len(x), int),
        mesh_points_m=r["points_waves"] * c.wavelength_m,
        triangles=r["triangles"],
        material_id=r["material_id"],
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle complex scalar fitted P1 optical FEM, E_z convention e^-iωt",
                "configuration": asdict(c),
                "diagnostics": d,
                "archival_study_only": archival_study,
                "rejected_native_screen": rejected,
                "scope": "Visible 450–700nm lossless transparent glass-like circular microrod, fixed illumination and near-field only. Fitted polygon, finite absorbing Robin scattered-field approximation or exact Dirichlet numerical control, independent analytical cylindrical transmission. No experimental calibration or full-vector/polarization coupling.",
                "representation": "Actual fitted triangular FE mesh and complex fields, query on fixed near-field disk; intensity normalized to incident field. No far-field data.",
                "production_approved": False,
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
        r = {k: a[k] for k in a.files if k not in ("query", "target")}
        q2, y = targets(c, r)
        if (
            not np.array_equal(a["query"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-13)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-6)
        ):
            raise ValueError("Optical near-field archive mismatch")
        d = audit(c, r)
        native_check(c, d)
        return d


def predicted_ledger(p):
    p = np.asarray(p, float)
    expected = p[:, 0] ** 2 + p[:, 1] ** 2
    scale = max(float(np.max(expected)), 1.0)
    return {
        "intensity_negative_scaled": float(max(0.0, -np.min(p[:, 2])) / scale),
        "intensity_complex_consistency_relative": float(
            np.linalg.norm(p[:, 2] - expected) / max(np.linalg.norm(expected), 1e-12)
        ),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Visible glass microrod near-field microscopy benchmark",
        domain="academic visible dielectric optics",
        fields=FIELDS,
        field_scale=(1.0, 1.0, 2.0),
        characteristic_length_m=550e-9,
        tolerance=0.1,
        geometry_params={"radius_m": (135e-9, 200e-9), "refractive_index": (1.43, 1.56)},
        operating_params={"wavelength_m": (460e-9, 650e-9)},
        reference={
            "name": "Fitted P1 scalar complex FEM and independent visible cylindrical transmission series",
            "implements": "solver",
            "provenance": "Transparent lossless glass-like educational microrod near-field; no material calibration.",
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("Unsafe label")
        x, n, q, y = simulate_native(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        return pp.lpm.case(spec, points=x, normals=n, query=q, target=y)

    return p, simulate


def run_convergence(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = VisibleGlassRod()
    configs = {
        f"mesh_{lab}": replace(
            c, boundary="exact_dirichlet", theta_cells=nt, inner_rings=ni, outer_rings=no
        )
        for lab, nt, ni, no in (("coarse", 32, 3, 12), ("medium", 64, 5, 22), ("fine", 96, 8, 34))
    }
    configs.update(
        {
            f"analytic_robin_{lab}": replace(
                c, boundary="analytic_robin", theta_cells=nt, inner_rings=ni, outer_rings=no
            )
            for lab, nt, ni, no in (
                ("coarse", 32, 3, 12),
                ("medium", 64, 5, 22),
                ("fine", 96, 8, 34),
            )
        }
    )
    configs.update(
        {
            f"robin_{lab}": replace(c, theta_cells=nt, inner_rings=ni, outer_rings=no)
            for lab, nt, ni, no in (
                ("coarse", 32, 3, 12),
                ("medium", 64, 5, 22),
                ("fine", 96, 8, 34),
            )
        }
    )
    configs.update(
        {
            f"boundary_{str(R)}": replace(
                c,
                outer_waves=R,
                theta_cells=128,
                inner_rings=8,
                outer_rings=int(np.ceil((R - c.radius_m / c.wavelength_m) / 0.05)),
            )
            for R in (1.4, 1.8, 2.4, 3.2)
        }
    )
    configs["contrast_free"] = replace(c, refractive_index=1.0)
    out = {}
    for label, conf in configs.items():
        simulate_native({}, {}, folder / label, config=conf, archival_study=True)
        with np.load(folder / label / "native_fields.npz", allow_pickle=False) as a:
            out[label] = audit(conf, a)
        out[label]["analytic_accuracy_screen"] = (
            "pass" if out[label]["near_field_complex_relative_l2"] <= 0.1 else "reject"
        )
        try:
            native_check(conf, out[label])
            out[label]["native_consistency_screen"] = "pass"
        except ValueError as exc:
            out[label]["native_consistency_screen"] = "reject"
            out[label]["reason"] = str(exc)
    data = {
        "resolutions": out,
        "mesh": "Exact Dirichlet control is retained as cavity-sensitive and nonmonotone; separate analytic Robin trace manufactured control avoids homogeneous artificial cavity. Unforced Robin series retains boundary model error. Rejected study archives never enter training.",
        "boundary": "Actual near-field analytical discrepancy versus varied outer radius, fixed 128 angles and approximate radial spacing .05 wavelengths; geometry/outer boundary approximation is not exact.",
        "scope": "Visible near-field microscopy only. Total lossless net contour flux and weak imaginary identity are numerical checks, not measured optical validation.",
    }
    (folder / "results.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    return data
