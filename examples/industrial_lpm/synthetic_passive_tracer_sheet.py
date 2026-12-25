"""Synthetic passive tracer sheet: actual native data and grouped LPM."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.synthetic_passive_tracer_sheet import (
    LIMITATIONS,
    TracerConfig,
    audit,
    solve,
)

CASE_NAME = "synthetic_passive_tracer_sheet"
FIELDS = {"tracer_quarter": "1", "tracer_half": "1", "tracer_final": "1"}


def config_for(g, o):
    return TracerConfig(**g, **o)


def geometry(c):
    x = np.linspace(0, c.length, c.nx + 1)
    y = np.linspace(0, c.width, c.ny + 1)
    p = np.vstack(
        [
            np.column_stack((x, np.zeros_like(x), np.zeros_like(x))),
            np.column_stack((x, np.full_like(x, c.width), np.zeros_like(x))),
            np.column_stack((np.zeros_like(y), y, np.zeros_like(y))),
            np.column_stack((np.full_like(y, c.length), y, np.zeros_like(y))),
        ]
    )
    n = np.vstack(
        [
            np.tile(v, (len(z), 1))
            for v, z in (
                ([0.0, -1.0, 0.0], x),
                ([0.0, 1.0, 0.0], x),
                ([-1.0, 0.0, 0.0], y),
                ([1.0, 0.0, 0.0], y),
            )
        ]
    )
    return p, n


def targets(c, r):
    q = r["query"].reshape(-1, 2)
    p = np.column_stack((q, np.zeros(len(q))))
    C = r["concentration"]
    return p, np.column_stack([C[k].ravel() for k in (c.n_steps // 4, c.n_steps // 2, c.n_steps)])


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
                "local_inventory_relative",
                "global_inventory_relative",
                "flux_archive_relative",
                "initial_max_scaled",
                "range_excess_scaled",
                "impermeable_flux_relative",
            )
        )
        > 1e-8
    ):
        raise ValueError("Native tracer inventory/maximum principle failed")
    p, n = geometry(c)
    q, y = targets(c, r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        groups=np.zeros(len(p), int),
        boundary_points_m=p,
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "Native positive implicit Euler FV",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": LIMITATIONS,
                "production_approved": False,
                "representation": "Dimensionless abstract sheet, generic coordinate slots not SI meters. Synthetic normalized tracer, three declared snapshots, full native time history, diffusivity, fluxes and removal ledger.",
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
        r = {k: a[k] for k in a.files if k not in ("query_m", "target")}
        q2, y = targets(c, r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-8)
        ):
            raise ValueError("Native abstract tracer archive/dataset mismatch")
        return audit(c, r)


def predicted_ledger(c, predicted):
    if predicted.shape != (c.nx * c.ny, 3) or not np.all(np.isfinite(predicted)):
        raise ValueError("Complete finite three-snapshot native query grid required")
    return {
        "range_excess_scaled": float(
            max(0, -np.min(predicted), np.max(predicted) - c.inlet) / c.inlet
        ),
        "startup_monotone_excess_scaled": float(
            max(0, -np.min(np.diff(predicted, axis=1))) / c.inlet
        ),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Dimensionless synthetic passive tracer diffusion sheet",
        domain="academic diffusion mathematics",
        fields=FIELDS,
        field_scale=(1.0, 1.0, 1.0),
        characteristic_length_m=1.0,
        tolerance=0.1,
        geometry_params={
            "length": (0.85, 1.15),
            "width": (0.55, 0.75),
            "diffusivity": (0.09, 0.15),
            "contrast": (0.35, 0.7),
            "anisotropy": (0.5, 0.8),
        },
        operating_params={"removal": (0.1, 0.25), "inlet": (0.85, 1.15), "duration": (0.9, 1.4)},
        reference={
            "name": "Native harmonic FV and independent mixed-boundary Fourier control",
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


def run_convergence(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = TracerConfig()
    r = {}
    for n in (1, 2, 3):
        for hom in (False, True):
            conf = replace(c, nx=16 * n, ny=12 * n, n_steps=640, homogeneous=hom)
            label = ("analytic_" if hom else "heterogeneous_") + str(n)
            _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
            r[label] = audit_native(folder / label / "native_fields.npz", {}, {}, q, y, config=conf)
    for n in (40, 80, 160, 320):
        conf = replace(c, n_steps=n, homogeneous=True, nx=64, ny=24)
        label = f"time_{n}"
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        r[label] = audit_native(folder / label / "native_fields.npz", {}, {}, q, y, config=conf)
    gates = {}
    for k in (
        "final_inventory",
        "removed_inventory",
        "injected_inventory",
        "mean_transverse_gradient",
    ):
        a, b = r["heterogeneous_2"][k], r["heterogeneous_3"][k]
        rel = abs(a - b) / max(abs(b), 1e-30)
        gates[k] = {"relative_change": rel, "threshold": 0.05, "passed": rel <= 0.05}
    (folder / "results.json").write_text(
        json.dumps(
            {"resolutions": r, "sensitivity": gates, "scope": LIMITATIONS},
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return r, gates
