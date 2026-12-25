"""LPM reference for static classroom fitted dielectric layers."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.low_voltage_layered_dielectric import (
    DielectricConfig,
    assemble,
    audit,
    exact,
    solve,
)

CASE_NAME = "low_voltage_layered_dielectric"
FIELDS = {"potential_v": "V"}


def config_for(g, o):
    return DielectricConfig(**g, **o)


def geometry(c, r):
    p = r["points"]
    b = p[r["boundary"]]
    n = np.zeros_like(b)
    n[b[:, 0] == 0, 0] = -1
    n[b[:, 0] == c.width, 0] = 1
    n[b[:, 1] == 0, 1] = -1
    n[b[:, 1] == 1, 1] = 1
    n /= np.linalg.norm(n, axis=1)[:, None]
    i = p[(p[:, 1] == c.interface) & (p[:, 0] > 0) & (p[:, 0] < c.width)]
    b = np.vstack((b, i))
    n = np.vstack((n, np.tile([0.0, 1.0], (len(i), 1))))
    return np.column_stack((b, np.zeros(len(b)))), np.column_stack((n, np.zeros(len(n))))


def targets(r):
    p = r["points"]
    return np.column_stack((p, np.zeros(len(p)))), r["phi"][:, None]


def native_check(c, d):
    keys = (
        "weak_relative",
        "boundary_relative",
        "global_balance",
        "energy_relative",
        "mesh_area_relative",
    )
    if not c.manufactured:
        keys += (
            "normal_flux_relative",
            "lateral_flux_relative",
            "analytic_energy_relative",
            "continuous_l2",
            "continuous_h1",
        )
    if max(d[k] for k in keys) > 1e-8:
        raise ValueError(f"Native weak layer balance failed: {d}")


def simulate_native(g, o, folder, *, config=None):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    native_check(c, d)
    x, n = geometry(c, r)
    q, y = targets(r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=x,
        normals=n,
        groups=np.zeros(len(x), int),
        triangles=r["triangles"],
        abstract_mesh_points=r["points"],
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "Native sparse P1 Galerkin, layer-fitted mesh and relative permittivity",
                "configuration": asdict(c),
                "diagnostics": d,
                "production_approved": False,
                "scope": "Static <=1 V classroom exercise only. Analytic prescribed side values, lossless linear scalar isotropic layers. Normalized coordinates and normalized weak energy/flux, no device conversion, no breakdown or safety/rating. Manufactured mathematical volume source is a separate convergence control.",
                "representation": "Native triangular nodes and cell gradient, layer coefficient, complete weak load and reactions. Generic coordinate keys *_m contain normalized coordinates only.",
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
        r = {k: a[k] for k in a.files if k not in ("query_m", "target")}
        q2, y = targets(r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-8)
        ):
            raise ValueError("Native dielectric archive data mismatch")
        d = audit(c, r)
        native_check(c, d)
        return d


def predicted_ledger(c, predicted):
    p, tri, eps, area, grad, K, f, fix = assemble(c)
    if predicted.shape != (len(p), 1) or not np.all(np.isfinite(predicted)):
        raise ValueError("Complete finite nodal potential required")
    u = predicted[:, 0]
    r = K @ u - f
    free = np.setdiff1d(np.arange(len(p)), fix)
    g = np.einsum("eij,ei->ej", grad, u[tri])
    d = c.voltage / (c.interface / c.eps1 + (1 - c.interface) / c.eps2)
    energy = float(np.sum(area * eps * np.sum(g * g, axis=1)) / 2)
    exact_energy = c.width * d * c.voltage / 2
    return {
        "weak_relative": float(np.linalg.norm(r[free]) / max(d, c.voltage)),
        "boundary_relative": float(np.max(abs(u[fix] - exact(c, p[fix])[0])) / c.voltage),
        "normal_flux_relative": float(
            np.sqrt(np.sum(area * (eps * g[:, 1] - d) ** 2) / area.sum()) / d
        ),
        "lateral_flux_relative": float(
            np.sqrt(np.sum(area * (eps * g[:, 0]) ** 2) / area.sum()) / d
        ),
        "range_relative": float(max(0.0, -u.min(), u.max() - c.voltage) / c.voltage),
        "analytic_energy_relative": abs(energy - exact_energy) / exact_energy,
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Static classroom low-voltage two-layer scalar dielectric",
        domain="academic low-voltage electrostatics",
        fields=FIELDS,
        field_scale=(1.0,),
        characteristic_length_m=1.0,
        tolerance=0.1,
        geometry_params={"width": (0.8, 1.2), "interface": (0.3, 0.7)},
        operating_params={"eps1": (1.2, 2.7), "eps2": (2.8, 4.8), "voltage": (0.2, 0.95)},
        reference={
            "name": "Native interface-fitted Galerkin scalar weak reference",
            "implements": "solver",
            "provenance": "Direct independent piecewise-linear classroom limit. Normalized geometric coordinates; no hardware or physical energy conversion.",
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
    c = DielectricConfig()
    results = {}
    for mode, amp in (("exact", 0.0), ("manufactured", 0.05)):
        for n in (1, 2, 4):
            conf = replace(c, nx=12 * n, ny=6 * n, manufactured=amp)
            label = f"{mode}_{n}"
            _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
            results[label] = audit_native(
                folder / label / "native_fields.npz", {}, {}, q, y, config=conf
            )
    data = {
        "resolutions": results,
        "manufactured_orders": {
            "l2": float(
                np.log2(
                    results["manufactured_2"]["continuous_l2"]
                    / results["manufactured_4"]["continuous_l2"]
                )
            ),
            "h1": float(
                np.log2(
                    results["manufactured_2"]["continuous_h1"]
                    / results["manufactured_4"]["continuous_h1"]
                )
            ),
        },
        "scope": "Independent piecewise linear source-free exact field is resolved on every fitted mesh. Separate nonzero mathematical source uses sine-squared smooth-by-layer perturbation with continuous weighted normal flux at interface; no physical charge or engineered equipment.",
    }
    (folder / "results.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    return data
