"""Gray angular transport slab and grouped native LPM."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.gray_angular_phonon import (
    GrayPhononSlab,
    audit,
    ballistic_exact,
    quadrature,
    solve,
    steady_characteristics,
)

CASE_NAME = "gray_angular_phonon_slab"
FIELDS = {"temperature_deviation_k": "K", "heat_flux_w_m2": "W/m2"}


def config_for(g, o):
    return GrayPhononSlab(**g, **o)


def geometry(c):
    x = (np.arange(c.nx) + 0.5) * c.length_m / c.nx
    # Line is a true slab through-thickness coordinate; time is query-only.
    pts = np.column_stack((x, np.zeros_like(x), np.zeros_like(x)))
    normals = np.tile([0.0, 1.0, 0.0], (len(x), 1))
    return pts, normals


def targets(c, r):
    ix = r["report_indices"]
    z = r["angular_temperature_deviation_k"][ix]
    x = r["x_m"]
    times = r["t_s"][ix]
    mu, w = quadrature(c)
    # True area average onto 32 blocks at 64+ native cells; full angular arrays retained.
    block = max(1, c.nx // 32)
    if c.nx % block:
        raise ValueError("Query grid must divide native grid")
    reduced = z.reshape(len(ix), c.nx // block, block, c.angles).mean(axis=2)
    xx = x.reshape(-1, block).mean(axis=1)
    tt, xq = np.meshgrid(times * c.group_velocity_m_s, xx, indexing="ij")
    q = np.column_stack((xq.ravel(), tt.ravel(), np.zeros(tt.size)))
    y = np.stack(
        (reduced @ w, reduced @ (mu * w) * c.heat_capacity_j_m3k * c.group_velocity_m_s), axis=-1
    )
    return q, y.reshape(-1, 2)


def native_check(d):
    if (
        max(
            d[k]
            for k in (
                "recurrence_relative",
                "collision_relative",
                "energy_step_relative",
                "energy_global_relative",
                "antisymmetry_relative",
                "bound_violation_scaled",
            )
        )
        > 1e-8
        or d["cfl"] > 0.45 + 1e-12
    ):
        raise ValueError(f"Gray angular transport native check failed: {d}")


def simulate_native(g, o, folder, *, config=None):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    native_check(d)
    x, n = geometry(c)
    q, y = targets(c, r)
    np.savez_compressed(folder / "native_fields.npz", **r, query=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz", points_m=x, normals=n, groups=np.zeros(len(x), int)
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle gray linearized angular Boltzmann RTA finite volume",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": "Constant gray Cv, vg, tau, no spectral or polarization branches; isotropic energy-conserving relaxation, black diffuse thermal incoming populations, one-dimensional slab. No material-specific calibration or measured nanoscale heat transport.",
                "representation": "Full angular native substep histories, Gauss-Legendre weights, heat flux and time, query averages on 32 spatial blocks and 13 report times; query 2nd axis encodes vg*t in metres, not physical transverse distance.",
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
            or not np.allclose(target, y, rtol=1e-6, atol=1e-5)
        ):
            raise ValueError("Gray angular dataset mismatch")
        d = audit(c, r)
        native_check(d)
        return d


def predicted_ledger(c, pred):
    n = c.nx // max(1, c.nx // 32)
    p = np.asarray(pred, float).reshape(c.reports + 1, n, 2)
    T = p[..., 0]
    F = p[..., 1]
    scale = max(c.delta_temperature_k, 1.0)
    mu, w = quadrature(c)
    fmax = (
        c.delta_temperature_k
        / 2
        * np.sum(abs(mu) * w)
        * c.heat_capacity_j_m3k
        * c.group_velocity_m_s
    )
    return {
        "initial_temp_scaled": float(np.max(abs(T[0])) / scale),
        "initial_flux_scaled": float(np.max(abs(F[0])) / max(fmax, 1.0)),
        "temperature_bound_scaled": float(
            max(0.0, np.max(abs(T)) - c.delta_temperature_k / 2) / scale
        ),
        "flux_bound_scaled": float(max(0.0, np.max(abs(F)) - fmax) / max(fmax, 1.0)),
        "temperature_antisym_scaled": float(np.max(abs(T + T[:, ::-1])) / scale),
        "flux_symmetry_scaled": float(np.max(abs(F - F[:, ::-1])) / max(fmax, 1.0)),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Gray angular phonon BTE dielectric slab",
        domain="academic nanoscale thermal transport",
        fields=FIELDS,
        field_scale=(10.0, 2e10),
        characteristic_length_m=1e-7,
        tolerance=0.1,
        geometry_params={
            "length_m": (7e-8, 1.3e-7),
            "group_velocity_m_s": (2400.0, 3600.0),
            "heat_capacity_j_m3k": (1.4e6, 2e6),
            "knudsen": (0.25, 1.1),
        },
        operating_params={"delta_temperature_k": (12.0, 32.0), "flight_time": (4.0, 6.0)},
        reference={
            "name": "Native gray directional RTA transport with independent ballistic and stationary characteristics",
            "implements": "solver",
            "provenance": "Illustrative gray fixed material parameters, black incoming reservoirs; no spectral/material calibration.",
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
    c = GrayPhononSlab(flight_time=3.0)
    configs = {
        f"space_{lab}": replace(c, nx=n, max_step_flights=0.003)
        for lab, n in (("coarse", 32), ("medium", 64), ("fine", 128))
    }
    configs.update(
        {
            f"time_{lab}": replace(c, max_step_flights=dt)
            for lab, dt in (
                ("coarse", 0.006),
                ("medium", 0.003),
                ("fine", 0.0015),
                ("reference", 0.00075),
            )
        }
    )
    configs.update(
        {
            f"angle_{lab}": replace(c, angles=n, max_step_flights=0.003)
            for lab, n in (("coarse", 4), ("medium", 8), ("fine", 16), ("reference", 32))
        }
    )
    configs.update(
        {
            f"ballistic_{lab}": replace(
                c, scattering=False, flight_time=0.6, nx=n, max_step_flights=0.0015
            )
            for lab, n in (("coarse", 32), ("medium", 64), ("fine", 128))
        }
    )
    configs["steady_transient"] = replace(c, flight_time=20.0, reports=20)
    result = {}
    fields = {}
    for label, conf in configs.items():
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        path = folder / label / "native_fields.npz"
        result[label] = audit_native(path, {}, {}, q, y, config=conf)
        fields[label] = y
        if not conf.scattering:
            with np.load(path, allow_pickle=False) as a:
                result[label].update(ballistic_exact(conf, a))
    scale = np.array([10.0, 2e10])
    for prefix, refname in (("space", "fine"), ("time", "reference"), ("angle", "reference")):
        reference = fields[f"{prefix}_{refname}"]
        for label in ("coarse", "medium", "fine"):
            if label != refname:
                result[f"{prefix}_{label}"]["scaled_l2_vs_reference"] = float(
                    np.linalg.norm((fields[f"{prefix}_{label}"] - reference) / scale)
                    / np.linalg.norm(reference / scale)
                )
    stationary = {}
    for kn in (0.45, 0.1, 0.05, 0.025):
        conf = replace(c, knudsen=kn, nx=256 if kn != 0.45 else 64)
        sol = steady_characteristics(conf)
        d = {k: v for k, v in sol.items() if np.isscalar(v)}
        np.savez_compressed(folder / f"stationary_kn_{kn}.npz", **sol)
        stationary[str(kn)] = d
        if kn == 0.45:
            with np.load(folder / "steady_transient/native_fields.npz", allow_pickle=False) as a:
                z = a["angular_temperature_deviation_k"][-1]
                d["transient_angle_l2_vs_independent"] = float(
                    np.linalg.norm(z - sol["angular_temperature_deviation_k"])
                    / np.linalg.norm(sol["angular_temperature_deviation_k"])
                )
    data = {
        "resolutions": result,
        "independent_stationary": stationary,
        "space": "Conservative common 32-block labels and 13 reports, fixed .003 flight max dt.",
        "time": "Fixed 64 cells, distinct .006/.003/.0015/.00075 max dt.",
        "angle": "Gauss-Legendre 4/8/16/32 angles, same spatial and temporal settings.",
        "limit": "Independent collisionless cell-average flight-front exact solution; independently coupled steady exponential characteristics, compare Fourier k=Cv*vg^2*tau/3 as Kn tends to zero (boundary resistance remains).",
    }
    (folder / "results.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    return data
