"""Dimensionless benign linear diffusion-decay grouped LPM."""

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.abstract_linear_reaction_diffusion import (
    DecayConfig,
    audit,
    solve,
    targets,
)

CASE_NAME = "abstract_linear_reaction_diffusion"
FIELDS = {"scalar_half": "1", "scalar_final": "1"}


def config_for(g, o):
    return DecayConfig(**g, **o)


def geometry(c):
    x = np.linspace(0, c.length, 17)
    y = np.linspace(0, c.height, 17)
    p = np.vstack(
        (
            np.column_stack((x, 0 * x, 0 * x)),
            np.column_stack((x, 0 * x + c.height, 0 * x)),
            np.column_stack((0 * y, y, 0 * y)),
            np.column_stack((0 * y + c.length, y, 0 * y)),
        )
    )
    return p, np.repeat([[0.0, -1, 0], [0.0, 1, 0], [-1.0, 0, 0], [1.0, 0, 0]], 17, axis=0)


def output(c, r):
    q = np.column_stack((r["x"].ravel(), r["y"].ravel(), np.zeros(r["x"].size)))
    return q, targets(c, r).reshape(-1, 2)


def native_check(d):
    if (
        max(
            d[k]
            for k in (
                "balance_relative",
                "local_equation_relative",
                "boundary_abs_error",
                "negative_violation",
                "maximum_principle_violation",
                "mass_increase_relative",
            )
        )
        > 1e-8
    ):
        raise ValueError(f"Native mathematical scalar balance failed: {d}")
    if d["continuum_relative_l2"] > 0.005 or d["semidiscrete_relative_l2"] > 0.0001:
        raise ValueError(f"Independent scalar mode accuracy failed: {d}")


def simulate_native(g, o, folder, *, config=None, screen=True):
    c = config or config_for(g, o)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    p, n = geometry(c)
    q, y = output(c, r)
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
                "configuration": asdict(c),
                "diagnostics": d,
                "solver": "Native conservative five-point diffusion and first-order mathematical sink, Crank Nicolson",
                "scope": "Pure dimensionless harmless mathematical diffusion-decay; zero Dirichlet edge, sine mode initial, optional second harmonic. Not physical chemistry, clinical use, synthesis or material qualification.",
                "production_approved": False,
                "representation": "Mathematical rectangle with actual nodal chart and entire scalar time history, z=0 display only.",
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
    c = config or config_for(g, o)
    with np.load(path, allow_pickle=False) as a:
        r = {k: a[k] for k in ("x", "y", "time", "scalar_history")}
        q2, y = output(c, r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-8)
        ):
            raise ValueError("Archived mathematical scalar target mismatch")
        d = audit(c, r)
        if screen:
            native_check(d)
        return d


def predicted_ledger(c, predicted):
    y = np.asarray(predicted).reshape(c.ny + 1, c.nx + 1, 2)
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite learned scalar")
    m = y[1:-1, 1:-1].sum(axis=(0, 1))
    return {
        "boundary_abs_error": float(
            max(np.max(abs(y[[0, -1], :, :])), np.max(abs(y[:, [0, -1], :])))
        ),
        "negative_violation": max(0.0, float(-y.min())),
        "maximum_principle_violation": max(
            0.0, float(y.max() - c.amplitude * (1 + abs(c.harmonic)))
        ),
        "mass_increase_relative": max(0.0, float(m[1] - m[0]) / max(abs(m[0]), 1e-12)),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Abstract linear diffusion and decay rectangle",
        domain="dimensionless mathematical scalar PDE",
        fields=FIELDS,
        field_scale=(1.0, 1.0),
        characteristic_length_m=1.0,
        tolerance=0.1,
        geometry_params={"length": (0.85, 1.3), "height": (0.85, 1.25)},
        operating_params={
            "D": (0.012, 0.03),
            "decay": (0.15, 0.65),
            "amplitude": (0.5, 0.8),
            "harmonic": (-0.12, 0.12),
            "duration": (0.7, 1.2),
        },
        reference={
            "name": "Native conservative CN and independent separated continuum/semidiscrete modes",
            "implements": "solver",
            "provenance": "Pure dimensionless benign mathematical scalar; legacy sine unit-square retained.",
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
    c = DecayConfig()
    cases = {f"grid_{n}": replace(c, nx=n, ny=n, steps=8 * n) for n in (8, 16, 32, 64)}
    cases.update({f"time_{n}": replace(c, nx=12, ny=12, steps=n) for n in (8, 16, 32, 64)})
    cases["legacy"] = DecayConfig(D=0.01, decay=0.5, amplitude=1.0, harmonic=0)
    cases["zero_decay"] = replace(c, decay=0)
    cases["zero_initial"] = replace(c, amplitude=0)
    results = {}
    for name, conf in cases.items():
        _, _, q, y = simulate_native({}, {}, folder / name, config=conf, screen=False)
        d = audit_native(
            folder / name / "native_fields.npz", {}, {}, q, y, config=conf, screen=False
        )
        try:
            native_check(d)
            d["native_screen"] = "PASS"
        except ValueError as exc:
            d["native_screen"] = "REJECT"
            d["screen_reason"] = str(exc)
        results[name] = d
    d = {
        "resolutions": results,
        "space_order": [
            float(
                np.log2(
                    results[f"grid_{n}"]["spatial_mode_relative_l2"]
                    / results[f"grid_{2 * n}"]["spatial_mode_relative_l2"]
                )
            )
            for n in (8, 16, 32)
        ],
        "time_order": [
            float(
                np.log2(
                    results[f"time_{n}"]["semidiscrete_relative_l2"]
                    / results[f"time_{2 * n}"]["semidiscrete_relative_l2"]
                )
            )
            for n in (8, 16, 32)
        ],
        "scope": "Independent continuum and semidiscrete mode convergence, exact zero and diffusion-only controls; no physical chemistry.",
    }
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
