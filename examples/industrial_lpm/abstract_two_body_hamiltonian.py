"""Isolated abstract dimensionless two-mass Hamiltonian LPM."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.abstract_two_body_hamiltonian import (
    AbstractTwoBodyConfig,
    audit,
    initial,
    invariants,
    solve,
)

CASE_NAME = "abstract_two_body_hamiltonian"
FIELDS = {f"{field}{i}": "dimensionless" for i in (1, 2) for field in ("x", "y", "vx", "vy")}


def config_for(g, o):
    return AbstractTwoBodyConfig(**g, **o)


def geometry(c):
    # The actual varying mathematical time interval, not a physical object.
    t = np.linspace(0, c.period, 17)
    x = np.column_stack((t, np.zeros(len(t)), np.zeros(len(t))))
    n = np.tile([0.0, 1.0, 0.0], (len(t), 1))
    n[0] = [-1.0, 0.0, 0.0]
    n[-1] = [1.0, 0.0, 0.0]
    return x, n


def targets(c, r):
    ids = np.unique(np.linspace(0, c.steps, min(129, c.steps + 1), dtype=int))
    t = r["time"][ids]
    p = r["position"][ids]
    v = r["velocity"][ids]
    return np.column_stack((t, np.zeros(len(t)), np.zeros(len(t)))), np.column_stack(
        (p[:, 0], v[:, 0], p[:, 1], v[:, 1])
    )


def native_check(d):
    if (
        max(
            d[k]
            for k in (
                "position_recurrence_max",
                "velocity_recurrence_max",
                "initial_max",
                "angular_relative",
                "linear_momentum_max",
                "barycenter_max",
            )
        )
        > 1e-9
    ):
        raise ValueError("Native isolated mathematical invariant/recurrence failed")
    if (
        max(
            d["position_relative_l2"],
            d["velocity_relative_l2"],
            d["cycle_position_return"],
            d["cycle_velocity_return"],
        )
        > 0.01
        or d["energy_relative"] > 0.002
    ):
        raise ValueError(f"Native abstract time-discretization screen failed: {d}")


def simulate_native(g, o, folder, *, config=None, screen=True):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    x, n = geometry(c)
    q, y = targets(c, r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=x,
        normals=n,
        groups=np.zeros(len(x), int),
        math_time=r["time"],
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "Native dimensionless two-mass symplectic Verlet Hamiltonian, independent bracketed analytical ellipse",
                "configuration": asdict(c),
                "diagnostics": d,
                "production_approved": False,
                "scope": "Pure isolated autonomous mathematical two-point-mass natural periodic curve, total mass/coupling one, barycenter at rest, no physical unit mapping, external objects, navigation, propulsion, controls, optimization or application. Existing dimensional astrophysics preset untouched and not validated.",
                "representation": "Actual dimensionless time/history, both mass positions and derivatives, auxiliary time interval tokens (generic *_m API keys only). No physical CAD, no mapping to terrestrial or engineered objects.",
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    if screen:
        native_check(d)
    return x, n, q, y


def audit_native(path, g, o, q, target, *, config=None, screen=True):
    c = config_for(g, o) if config is None else config
    with np.load(path, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files if k not in ("query_m", "target")}
        q2, y = targets(c, r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-7)
        ):
            raise ValueError("Native abstract two-mass archive mismatch")
        d = audit(c, r)
        if screen:
            native_check(d)
        return d


def predicted_ledger(c, predicted):
    z = np.asarray(predicted, float)
    if z.ndim != 2 or z.shape[1] != 8 or not np.all(np.isfinite(z)):
        raise ValueError("Complete finite learned mathematical state required")
    p = np.stack((z[:, :2], z[:, 4:6]), axis=1)
    v = np.stack((z[:, 2:4], z[:, 6:8]), axis=1)
    p0, v0 = initial(c)
    sep = np.linalg.norm(p[:, 1] - p[:, 0], axis=1)
    e0 = -c.masses.prod() / (2 * c.scale)
    h0 = c.masses.prod() * np.sqrt(c.scale * (1 - c.eccentricity**2))
    if np.min(sep) < 1e-8:
        E = np.full(len(z), 1e6)
        H = E
        P = np.sum(c.masses[None, :, None] * v, axis=1)
        B = np.sum(c.masses[None, :, None] * p, axis=1)
    else:
        E, H, P, B, _ = invariants(c, p, v)
    return {
        "energy_relative": float(np.max(abs(E - e0)) / abs(e0)),
        "angular_relative": float(np.max(abs(H - h0)) / abs(h0)),
        "linear_momentum_max": float(np.max(np.linalg.norm(P, axis=1))),
        "barycenter_max": float(np.max(np.linalg.norm(B, axis=1))),
        "initial_relative": float(
            max(
                np.linalg.norm(p[0] - p0) / np.linalg.norm(p0),
                np.linalg.norm(v[0] - v0) / np.linalg.norm(v0),
            )
        ),
        "periodic_return_relative": float(
            max(
                np.linalg.norm(p[-1] - p[0]) / np.linalg.norm(p0),
                np.linalg.norm(v[-1] - v[0]) / np.linalg.norm(v0),
            )
        ),
        "noncoincident_violation": float(max(0.0, 0.2 - np.min(sep))),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Abstract isolated dimensionless two-mass Hamiltonian",
        domain="pure mathematical dynamical system",
        fields=FIELDS,
        field_scale=(1.0,) * 8,
        characteristic_length_m=1.0,
        tolerance=0.1,
        geometry_params={"scale": (0.8, 1.2), "eccentricity": (0.08, 0.32)},
        operating_params={"mass_fraction": (0.30, 0.48), "angle": (-0.3, 0.3)},
        reference={
            "name": "Native isolated dimensionless Hamiltonian Verlet and independent mathematical ellipse",
            "implements": "solver",
            "provenance": "Groups are different abstract mathematical time intervals and coefficients, not physical geometry. No real unit mapping or operational use.",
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
    cases = {}
    for label, c in (
        ("circle", AbstractTwoBodyConfig(eccentricity=0.0)),
        ("ellipse", AbstractTwoBodyConfig(eccentricity=0.3)),
    ):
        for n in (64, 128, 256, 512, 1024):
            cases[f"{label}_{n}"] = replace(c, steps=n)
    results = {}
    for label, c in cases.items():
        _, _, q, y = simulate_native({}, {}, folder / label, config=c, screen=False)
        d = audit_native(folder / label / "native_fields.npz", {}, {}, q, y, config=c, screen=False)
        try:
            native_check(d)
            d["native_screen"] = "PASS"
        except ValueError as exc:
            d["native_screen"] = "REJECT"
            d["screen_reason"] = str(exc)
        results[label] = d
    data = {
        "resolutions": results,
        "scope": "Pure dimensionless time refinement and invariant checks; no operational or physical unit conversion.",
    }
    (folder / "results.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    return data
