"""Native OpenFOAM 3D classroom cavity campaign and independent study."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_cavity_openfoam import (
    BENCHMARK_SOURCE,
    LIMITATIONS,
    PUBLISHED_RE100,
    CavityConfig,
    centerline,
    diagnostics,
    load_native,
    run_case,
)

CASE_NAME = "civil_cavity_openfoam"
FIELDS = {"ux_m_s": "m/s", "uy_m_s": "m/s", "uz_m_s": "m/s", "kinematic_pressure_m2_s2": "m^2/s^2"}


def config_for(g, o):
    return CavityConfig(**g, **o)


def geometry(r):
    i = r["patch_id"] > 0
    return r["face_centers_m"][i], r["face_area_vector_m2"][i] / r["face_area_m2"][i, None]


def targets(r):
    p = r["kinematic_pressure_m2_s2"][-1]
    return r["centers_m"], np.column_stack(
        (r["velocity_m_s"][-1], p - np.average(p, weights=r["volumes_m3"]))
    )


def native_check(d):
    for k, tol in (
        ("local_mass_relative", 1e-7),
        ("global_mass_relative", 1e-10),
        ("wall_flux_relative", 1e-10),
        ("lid_bc_relative", 1e-12),
        ("wall_bc_relative", 1e-12),
        ("volume_relative", 1e-10),
        ("spanwise_symmetry_relative", 1e-6),
        ("volume_mean_velocity_relative", 0.02),
    ):
        if d[k] > tol:
            raise ValueError(f"Native cavity {k}={d[k]} exceeds {tol}")


def simulate_native(g, o, folder, *, config=None, screen=True):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    run_case(c, folder / "foam")
    r = load_native(c, folder / "foam")
    d = diagnostics(c, r)
    p, n = geometry(r)
    q, y = targets(r)
    z, u, _, _ = centerline(c, r)
    np.savez_compressed(
        folder / "native_fields.npz", **r, query_m=q, target=y, centerline_z=z, centerline_u=u
    )
    np.savez_compressed(
        folder / "geometry.npz", points_m=p, normals=n, groups=r["patch_id"][r["patch_id"] > 0]
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "OpenFOAM icoFoam",
                "configuration": asdict(c),
                "diagnostics": d,
                "production_approved": False,
                "scope": LIMITATIONS,
                "derived_nu_m2_s": c.nu,
                "actual_end_time_s": c.end_time,
                "pressure": "Kinematic pressure with volume-mean gauge removed in labels, raw pressure retained.",
                "representation": "Actual 3D hexahedral mesh, PISO pressure-corrected native face flux, half/final state, wall values, final cell-centred targets. Native OpenFOAM dictionaries/logs in foam directory.",
                "independent_benchmark": BENCHMARK_SOURCE,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    if screen:
        native_check(d)
    return p, n, q, y


def audit_native(path, g, o, q, target, *, config=None, screen=True):
    c = config_for(g, o) if config is None else config
    with np.load(path, allow_pickle=False) as a:
        r = {
            k: a[k]
            for k in a.files
            if k not in ("query_m", "target", "centerline_z", "centerline_u")
        }
        q2, y = targets(r)
        z, u, _, _ = centerline(c, r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.array_equal(a["centerline_z"], z)
            or not np.array_equal(a["centerline_u"], u)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-7)
        ):
            raise ValueError("Native cavity archive mismatch")
        d = diagnostics(c, r)
        if screen:
            native_check(d)
        return d


def predicted_ledger(c, q, pred):
    q = np.asarray(q)
    pred = np.asarray(pred)
    if q.shape != (c.n**3, 3) or pred.shape != (c.n**3, 4) or not np.all(np.isfinite(pred)):
        raise ValueError("Complete native cell-centred cavity prediction required")
    # Query comes from float32 saved model coordinates; group each coordinate
    # after rounding to the known regular lattice index, no geometry leakage.
    dx = np.array([c.length_m, c.width_m, c.height_m]) / c.n
    ijk = np.rint(q / dx - 0.5).astype(int)
    if (
        np.min(ijk) < 0
        or np.max(ijk) >= c.n
        or len(np.unique(ijk, axis=0)) != len(q)
        or not np.allclose(q, (ijk + 0.5) * dx, rtol=1e-6, atol=1e-8)
    ):
        raise ValueError("Invalid predicted cavity query lattice")
    a = np.empty((c.n, c.n, c.n, 4))
    a[tuple(ijk.T)] = pred
    v = a[..., :3]
    mir = v[:, ::-1, :, :] * [1, -1, 1]
    return {
        "spanwise_symmetry_relative": float(
            np.linalg.norm(v - mir) / max(np.linalg.norm(v), 1e-30)
        ),
        "volume_mean_velocity_relative": float(
            np.linalg.norm(v.mean(axis=(0, 1, 2))) / c.lid_speed_m_s
        ),
        "pressure_gauge_relative": float(abs(a[..., 3].mean()) / c.lid_speed_m_s**2),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil 3D lid-driven cavity transient OpenFOAM",
        domain="incompressible civilian classroom CFD",
        fields=FIELDS,
        field_scale=(0.08, 0.08, 0.08, 0.0064),
        characteristic_length_m=0.8,
        tolerance=0.1,
        geometry_params={"length_m": (0.7, 1.0), "width_m": (0.7, 1.0), "height_m": (0.7, 1.0)},
        operating_params={"lid_speed_m_s": (0.05, 0.1), "reynolds": (20.0, 60.0)},
        reference={
            "name": "Native OpenFOAM icoFoam orthogonal hexahedral PISO",
            "implements": "solver",
            "provenance": "Native actual face flux, moving lid and no-slip walls; independent published Re=100 cube comparison separate from training.",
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
    c = CavityConfig()
    cases = {f"mesh_{n}": replace(c, n=n) for n in (8, 16, 24)}
    cases.update({f"time_{s}": replace(c, n=16, steps=s) for s in (80, 160, 320)})
    # Independent published steady cube comparison: long nondimensional
    # duration and half-to-final check, not assumed steady merely by a label.
    cases["published_re100"] = replace(c, reynolds=100.0, duration_star=24.0, n=24, steps=480)
    results = {}
    for label, conf in cases.items():
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf, screen=False)
        d = audit_native(
            folder / label / "native_fields.npz", {}, {}, q, y, config=conf, screen=False
        )
        try:
            native_check(d)
            d["native_screen"] = "PASS"
        except ValueError as exc:
            d["native_screen"] = "REJECT"
            d["screen_reason"] = str(exc)
        results[label] = d
        (folder / "results_partial.json").write_text(
            json.dumps(results, indent=2, allow_nan=False) + "\n"
        )
    checks = {}
    for k in (
        "mean_kinetic_energy_over_lid2",
        "centerline_u_min_over_lid",
        "centerline_z_min_over_height",
        "kinematic_pressure_range_m2_s2",
    ):
        for label, a, b, tol in (
            ("mesh", "mesh_16", "mesh_24", 0.05),
            ("time", "time_160", "time_320", 0.03),
        ):
            v = abs(results[a][k] - results[b][k]) / max(abs(results[b][k]), 1e-30)
            checks[label + "_" + k] = {
                "relative_difference": v,
                "tolerance": tol,
                "passed": v <= tol,
            }
    b = results["published_re100"]
    published = {
        k: abs(
            b["centerline_u_min_over_lid" if "u_min" in k else "centerline_z_min_over_height"] - v
        )
        / abs(v)
        for k, v in PUBLISHED_RE100.items()
    }
    d = {
        "resolutions": results,
        "checks": checks,
        "published_reference": PUBLISHED_RE100,
        "published_relative_errors": published,
        "published_steady_screen": b["half_to_final_relative"] <= 0.01,
        "published_source": BENCHMARK_SOURCE,
        "scope": "Native numerical refinement; published independent 3D steady Re100 extrema, only interpret if steady screen passes. No locked selection.",
    }
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
