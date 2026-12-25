"""Local Cartesian atmospheric shallow-water reference: grouped LPM."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.atmospheric_channel import (
    AtmosphericChannel,
    analytical_control,
    audit,
    coordinates,
    initial,
    solve,
)

CASE_NAME = "local_atmospheric_shallow_water"
FIELDS = {"height_anomaly_m": "m", "u_m_s": "m/s", "v_m_s": "m/s"}


def config_for(g, o):
    return AtmosphericChannel(**g, **o)


def geometry(c):
    x, y = coordinates(c)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    # Geometry context is the real initial layer surface, not spherical terrain.
    h = initial(c)[..., 0]
    pts = np.column_stack((xx.ravel(), yy.ravel(), h.ravel()))
    hx, hy = np.gradient(h, c.length_m / c.nx, c.width_m / c.ny)
    n = np.column_stack((-hx.ravel(), -hy.ravel(), np.ones(h.size)))
    n /= np.linalg.norm(n, axis=1)[:, None]
    return pts, n


def reduced(c, q):
    # Conservative area averages over fixed 2x2 default blocks, not point
    # subsampling. Raw full-resolution states remain in the archive.
    sx = max(1, c.nx // 16)
    sy = max(1, c.ny // 8)
    if c.nx % sx or c.ny % sy:
        raise ValueError("Report grid must divide cell grid")
    return q.reshape(len(q), c.nx // sx, sx, c.ny // sy, sy, 3).mean(axis=(2, 4))


def targets(c, r):
    ix = r["report_indices"][:: max(1, c.reports // 6)]
    if ix[-1] != r["report_indices"][-1]:
        ix = np.r_[ix, r["report_indices"][-1]]
    z = reduced(c, r["state"][ix])
    x = (np.arange(z.shape[1]) + 0.5) * c.length_m / z.shape[1]
    y = (np.arange(z.shape[2]) + 0.5) * c.width_m / z.shape[2]
    # Mathematical time coordinate encoded by fixed 100 m/s. This is not
    # physical altitude; preserve every physical time in native archive.
    tt, xx, yy = np.meshgrid(r["t"][ix] * 100, x, y, indexing="ij")
    q = np.column_stack((xx.ravel(), yy.ravel(), tt.ravel()))
    a = np.concatenate(((z[..., 0] - c.depth_m)[..., None], z[..., 1:] / z[..., 0, None]), axis=-1)
    return q, a.reshape(-1, 3)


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
                "mass_relative",
                "momentum_step_relative",
                "recurrence_relative",
                "wall_mass_flux_max",
            )
        )
        > 1e-8
        or d["cfl_max"] > 0.45
        or d["energy_growth_relative"] > 0.01
    ):
        raise ValueError(f"Native local channel verification failed: {d}")
    q, a = targets(c, r)
    pts, n = geometry(c)
    np.savez_compressed(folder / "native_fields.npz", **r, query=q, target=a)
    np.savez_compressed(
        folder / "geometry.npz", points_m=pts, normals=n, groups=np.zeros(len(pts), int)
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle nonlinear hydrostatic local Cartesian shallow-water finite volume",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": "Local SI f-plane flat-bottom wet-layer channel, periodic x, reflected meridional wall normal momentum. No global spherical, stratified, moist, radiative, climate or forecast validation. Independent controls verify only specified numerical limits.",
                "representation": "Full native states every substep. Model labels are conservative rectangular block averages, h-H0 and velocity from block mean momenta, and seven report times (x,y,100*t), not literal 3D atmospheric altitude.",
                "production_approved": False,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return pts, n, q, a


def audit_native(path, g, o, q, target, *, config=None):
    c = config_for(g, o) if config is None else config
    with np.load(path, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files if k not in ("query", "target")}
        q2, y = targets(c, r)
        if (
            not np.array_equal(a["query"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-7)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-6)
        ):
            raise ValueError("Native channel dataset mismatch")
        return audit(c, r)


def predicted_ledger(c, predicted):
    z = reduced(c, initial(c)[None])
    ni, nj = z.shape[1:3]
    p = predicted.reshape(-1, ni, nj, 3)
    h = p[..., 0] + c.depth_m
    scale = max(c.height_amplitude_m, 1e-9)
    vel = max(np.sqrt(c.gravity_m_s2 / c.depth_m) * scale, 1e-9)
    i = z[0, ..., 0] - c.depth_m
    en = np.mean(
        0.5 * h * (p[..., 1] ** 2 + p[..., 2] ** 2) + 0.5 * c.gravity_m_s2 * p[..., 0] ** 2,
        axis=(1, 2),
    )
    e0 = np.mean(0.5 * c.gravity_m_s2 * i * i)
    return {
        "initial_height_scaled": float(np.sqrt(np.mean((p[0, ..., 0] - i) ** 2)) / scale),
        "initial_velocity_scaled": float(np.sqrt(np.mean(p[0, ..., 1:] ** 2)) / vel),
        "mass_anomaly_scaled": float(np.max(abs(p[..., 0].mean(axis=(1, 2)) - i.mean())) / scale),
        "height_nonpositive": float(max(0.0, -np.min(h)) / c.depth_m),
        "energy_growth_scaled": float(max(0.0, np.max(en) - e0) / max(e0, 1e-12)),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Local rotating shallow-water numerical reference",
        domain="idealized atmospheric dynamics",
        fields=FIELDS,
        field_scale=(5.0, 1.0, 1.0),
        characteristic_length_m=1.2e6,
        tolerance=0.1,
        geometry_params={
            "length_m": (1.0e6, 1.4e6),
            "width_m": (5e5, 7e5),
            "depth_m": (420.0, 580.0),
            "height_amplitude_m": (3.0, 7.0),
        },
        operating_params={"coriolis_s": (5e-5, 1.1e-4), "end_s": (4000.0, 5200.0)},
        reference={
            "name": "Native conservative local f-plane channel, separate linear travelling-wave control",
            "implements": "solver",
            "provenance": "Finite-volume numerical reference on flat Cartesian SI coordinates, not legacy global degree grid.",
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("Unsafe case label")
        x, n, q, y = simulate_native(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        return pp.lpm.case(spec, points=x, normals=n, query=q, target=y)

    return p, simulate


def run_convergence(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = AtmosphericChannel()
    configs = {
        f"space_{label}": replace(c, nx=n, ny=n // 2, max_dt_s=15.0)
        for label, n in (("coarse", 16), ("medium", 32), ("fine", 64))
    }
    configs.update(
        {
            f"time_{label}": replace(c, max_dt_s=dt)
            for label, dt in (
                ("coarse", 30.0),
                ("medium", 15.0),
                ("fine", 7.5),
                ("reference", 3.75),
            )
        }
    )
    configs.update(
        {
            f"travel_{label}": replace(
                c,
                initial="travel",
                coriolis_s=0.0,
                height_amplitude_m=0.01,
                nx=n,
                ny=n // 2,
                max_dt_s=15.0,
            )
            for label, n in (("coarse", 16), ("medium", 32), ("fine", 64))
        }
    )
    configs["rest"] = replace(c, initial="rest", height_amplitude_m=0.0)
    configs["geostrophic"] = replace(c, initial="geostrophic", height_amplitude_m=1.0)
    results = {}
    fields = {}
    for label, conf in configs.items():
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        path = folder / label / "native_fields.npz"
        results[label] = audit_native(path, {}, {}, q, y, config=conf)
        with np.load(path, allow_pickle=False) as a:
            if conf.initial != "pulse":
                results[label].update(analytical_control(conf, a))
            fields[label] = a["target"]
    for label in ("space_coarse", "space_medium"):
        ref = fields["space_fine"]
        results[label]["common_block_scaled_l2"] = float(
            np.linalg.norm((fields[label] - ref) / [5.0, 1.0, 1.0])
            / np.linalg.norm(ref / [5.0, 1.0, 1.0])
        )
    for label in ("time_coarse", "time_medium", "time_fine"):
        ref = fields["time_reference"]
        results[label]["fixed_grid_scaled_l2"] = float(
            np.linalg.norm((fields[label] - ref) / [5.0, 1.0, 1.0])
            / np.linalg.norm(ref / [5.0, 1.0, 1.0])
        )
    (folder / "results.json").write_text(
        json.dumps(
            {
                "resolutions": results,
                "space": "Common conservative 16x8 blocks at 7 report times; fixed 15s maximum step.",
                "time": "Fixed spatial grid against 3.75s maximum-step reference; not continuum error.",
                "analytic": "Travel uses linearized f=0 at amplitude .01m. Geostrophic control is independently steady, not exactly well-balanced by this discretization.",
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return results
