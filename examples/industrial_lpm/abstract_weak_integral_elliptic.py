"""Abstract dimensionless weak-integral elliptic exercise and LPM."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.abstract_weak_integral_elliptic import (
    LIMITATIONS,
    WeakIntegralConfig,
    assemble,
    audit,
    solve,
)

CASE_NAME = "abstract_weak_integral_elliptic"
FIELDS = {"scalar": "1"}


def config_for(g, o):
    return WeakIntegralConfig(**g, **o)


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
    normals = np.vstack(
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
    return p, normals


def targets(c, r):
    p = r["points"]
    return np.column_stack((p, np.zeros(len(p)))), r["scalar"][:, None]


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
                "weak_residual_relative",
                "dirichlet_relative",
                "weak_energy_relative",
                "global_balance_relative",
                "mesh_measure_relative",
                "volume_load_archive_relative",
                "natural_load_archive_relative",
                "reaction_archive_relative",
            )
        )
        > 1e-8
    ):
        raise ValueError("Native academic weak-integral verification failed")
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
                "solver": "Native sparse P1 Galerkin scalar elliptic weak integral",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": LIMITATIONS,
                "production_approved": False,
                "representation": "Dimensionless abstract rectangle, not meters. Finite-element nodes, triangles, boundary condition types, known volume and natural loads, scalar and Dirichlet reactions.",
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
            raise ValueError("Native academic weak archive/data mismatch")
        return audit(c, r)


def predicted_ledger(c, predicted):
    p, t, fix, edges, side, K, M, load, natural = assemble(c)
    if predicted.shape != (len(p), 1) or not np.all(np.isfinite(predicted)):
        raise ValueError("Complete finite native nodal field required")
    u = predicted[:, 0]
    rhs = load + natural
    A = K + c.reaction * M
    react = A @ u - rhs
    free = np.setdiff1d(np.arange(len(p)), fix)
    lhs = float(u @ A @ u)
    work = float(u @ rhs)
    return {
        "weak_residual_relative": float(
            np.linalg.norm(react[free]) / max(np.linalg.norm(rhs), 1e-30)
        ),
        "dirichlet_relative": float(np.max(abs(u[fix])) / c.amplitude),
        "weak_energy_relative": abs(lhs - work) / max(abs(lhs), abs(work), 1e-30),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Dimensionless academic scalar weak-integral elliptic exercise",
        domain="abstract mathematical PDE",
        fields=FIELDS,
        field_scale=(1.0,),
        characteristic_length_m=1.0,
        tolerance=0.1,
        geometry_params={"length": (1.0, 1.4), "width": (0.7, 1.0), "variation": (0.12, 0.28)},
        operating_params={"amplitude": (0.65, 0.95), "slope": (0.2, 0.4), "reaction": (0.4, 1.0)},
        reference={
            "name": "Native P1 Galerkin and independent continuous manufactured scalar integral",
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
    r = {}
    c = WeakIntegralConfig()
    for n in (1, 2, 3, 4):
        conf = replace(c, nx=12 * n, ny=10 * n)
        label = f"mesh_{n}"
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        r[label] = audit_native(folder / label / "native_fields.npz", {}, {}, q, y, config=conf)
    gates = {}
    for k in ("weak_energy", "scalar_integral", "dirichlet_reaction"):
        a, b = r["mesh_3"][k], r["mesh_4"][k]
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
