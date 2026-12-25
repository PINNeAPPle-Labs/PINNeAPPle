"""Classroom normalized low-voltage layered differential numerical experiment."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.classroom_dielectric_differential import (
    LIMITATIONS,
    DielectricConfig,
    audit,
    ledger,
    solve,
)

CASE_NAME = "classroom_dielectric_differential"
FIELDS = {"potential_v": "V"}


def config_for(g, o):
    return DielectricConfig(**g, **o)


def geometry(c):
    x = np.linspace(0, c.length, c.nx + 1)
    y = np.linspace(0, c.width, c.ny + 1)
    p = np.vstack(
        [
            np.column_stack((x, np.zeros_like(x), np.zeros_like(x))),
            np.column_stack((x, np.full_like(x, c.width), np.zeros_like(x))),
            np.column_stack((np.zeros_like(y), y, np.zeros_like(y))),
            np.column_stack((np.full_like(y, c.length), y, np.zeros_like(y))),
            np.column_stack(
                (np.full_like(y, c.length * c.interface_fraction), y, np.zeros_like(y))
            ),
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
                ([1.0, 0.0, 0.0], y),
            )
        ]
    )
    return p, n


def targets(c, r):
    q = r["query"].reshape(-1, 2)
    return np.column_stack((q, np.zeros(len(q)))), r["potential_v"].reshape(-1, 1)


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
                "local_flux_relative",
                "global_flux_relative",
                "side_flux_relative",
                "quadratic_identity_relative",
                "voltage_range_excess_scaled",
                "flux_archive_relative",
            )
        )
        > 1e-8
    ):
        raise ValueError("Native classroom differential balance failed")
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
                "solver": "Native differential FV exact integrated interface resistance",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": LIMITATIONS,
                "production_approved": False,
                "representation": "Voltage <=1V, normalized abstract x/y geometry, no SI dimensions; cell center potential, normalized flux/relative permittivity, interface-link transmissibility and optional mathematical source.",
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
            raise ValueError("Native normalized dielectric archive/data mismatch")
        return audit(c, r)


def predicted_ledger(c, predicted):
    if predicted.shape != (c.nx * c.ny, 1):
        raise ValueError("Complete native center grid required")
    return ledger(c, predicted.reshape(c.nx, c.ny))


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Classroom static low-voltage differential dielectric scalar",
        domain="academic normalized scalar differential equation",
        fields=FIELDS,
        field_scale=(1.0,),
        characteristic_length_m=1.0,
        tolerance=0.1,
        geometry_params={
            "length": (0.85, 1.15),
            "width": (0.65, 0.85),
            "interface_fraction": (0.32, 0.67),
            "eps_left": (1.5, 3.0),
            "eps_right": (3.5, 6.0),
        },
        operating_params={"voltage_v": (0.55, 1.0), "perturbation": (0.03, 0.08)},
        reference={
            "name": "Native unfitted-interface differential FV and continuous analytical scalar",
            "implements": "solver",
            "provenance": LIMITATIONS,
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
    r = {}
    c = DielectricConfig()
    for n in (1, 2, 3, 4):
        for mode in ("source_free", "manufactured"):
            conf = replace(
                c,
                nx=12 * n,
                ny=10 * n,
                perturbation=0.0 if mode == "source_free" else c.perturbation,
            )
            label = f"{mode}_{n}"
            _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
            r[label] = audit_native(folder / label / "native_fields.npz", {}, {}, q, y, config=conf)
    gates = {}
    for k in (
        "integrated_right_flux",
        "normalized_quadratic",
        "interface_link_mean",
        "transverse_flux_density_mean",
    ):
        a, b = r["manufactured_3"][k], r["manufactured_4"][k]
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
