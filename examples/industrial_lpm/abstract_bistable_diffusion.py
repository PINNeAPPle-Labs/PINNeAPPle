"""Abstract scalar bistable reaction-diffusion native grouped campaign."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from pinneapple_simulation.numerical_solvers.abstract_bistable_diffusion import (
    BistableConfig,
    audit,
    learned_diagnostics,
    solve,
)

CASE_NAME = "abstract_bistable_diffusion"
FIELDS = {"scalar_half": "dimensionless", "scalar_final": "dimensionless"}


def config_for(g, o):
    return BistableConfig(**g, **o)


def geometry(c):
    x = np.linspace(0, c.Lx, 17)
    y = np.linspace(0, c.Ly, 17)
    p = np.vstack(
        (
            np.column_stack((x, np.zeros_like(x), np.zeros_like(x))),
            np.column_stack((x, np.full_like(x, c.Ly), np.zeros_like(x))),
            np.column_stack((np.zeros_like(y), y, np.zeros_like(y))),
            np.column_stack((np.full_like(y, c.Lx), y, np.zeros_like(y))),
        )
    )
    normals = np.repeat(
        [[0.0, -1.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], len(x), axis=0
    )
    return p, normals


def targets(r):
    x = r["x_edges"]
    y = r["y_edges"]
    h = r["history"]
    xx, yy = np.meshgrid((x[:-1] + x[1:]) / 2, (y[:-1] + y[1:]) / 2, indexing="ij")
    q = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))
    return q, np.column_stack((h[len(h) // 2].ravel(), h[-1].ravel()))


def native_check(d):
    for k, tol in (
        ("local_update_max", 1e-12),
        ("reaction_archive_relative", 1e-10),
        ("global_source_balance_relative", 1e-10),
        ("wall_flux_max", 1e-12),
        ("bound_violation", 1e-12),
        ("energy_increase_relative", 1e-10),
        ("analytic_relative_l2", 0.005),
    ):
        if d.get(k, 0) > tol:
            raise ValueError(f"Native abstract scalar {k}={d[k]} exceeds {tol}")


def simulate_native(g, o, folder, *, config=None, screen=True):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    p, n = geometry(c)
    q, y = targets(r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        groups=np.zeros(len(p), int),
        x_edges=r["x_edges"],
        y_edges=r["y_edges"],
    )
    (folder / "solver_input.json").write_text(json.dumps(asdict(c), indent=2) + "\n")
    (folder / "solver.log").write_text(
        "Native SSPRK2 FV scalar integration completed.\n"
        + json.dumps(d, indent=2, allow_nan=False)
        + "\n"
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "Native conservative orthogonal FV bounded explicit SSPRK2 Allen–Cahn",
                "configuration": asdict(c),
                "diagnostics": d,
                "production_approved": False,
                "scope": "Pure abstract mathematical bistable scalar reaction diffusion, compatible cosine IC, homogeneous Neumann zero flux. Reaction creates/removes scalar integral, so source-balanced mass (not conservation of u alone). No people data, opinion prediction, influence or political applications. No validation of legacy social interpretation.",
                "representation": "Normalized rectangular grid, complete scalar time history, source/energy/mass ledger per step; half and final snapshots are target columns. Generic *_m coordinates dimensionless, no real geography.",
                "licence": "Apache-2.0",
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
        r = {k: a[k] for k in a.files if k not in ("query_m", "target")}
        q2, y = targets(r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-7)
        ):
            raise ValueError("Native abstract scalar archive mismatch")
        d = audit(c, r)
        if screen:
            native_check(d)
        return d


def predicted_ledger(c, q, pred):
    return learned_diagnostics(c, q, pred)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Abstract bistable scalar reaction diffusion",
        domain="dimensionless mathematical PDE",
        fields=FIELDS,
        field_scale=(1.0, 1.0),
        characteristic_length_m=1.0,
        tolerance=0.1,
        geometry_params={"Lx": (0.85, 1.15), "Ly": (0.85, 1.15)},
        operating_params={
            "D": (0.007, 0.018),
            "alpha": (0.25, 0.9),
            "bias": (-0.12, 0.12),
            "amplitude": (0.2, 0.5),
        },
        reference={
            "name": "Native bounded SSPRK2 FV source balance, analytic pure diffusion/homogeneous reaction",
            "implements": "solver",
            "provenance": "Synthetic mathematical rectangle and scalar initial field, not people data or social modeling.",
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
    c = BistableConfig()
    cases = {f"diffusion_{n}": replace(c, n=n, steps=480, alpha=0) for n in (12, 24, 48)}
    cases.update({f"nonlinear_{n}": replace(c, n=n, steps=480) for n in (12, 24, 48)})
    cases.update({f"time_{s}": replace(c, steps=s) for s in (40, 80, 160, 320, 640)})
    cases["reaction_exact"] = replace(c, amplitude=0, bias=0.3, steps=320)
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
    with np.load(folder / "nonlinear_48/native_fields.npz", allow_pickle=False) as r:
        x = r["x_edges"]
        y = r["y_edges"]
        f = r["history"][-1]
        interp = RegularGridInterpolator(((x[:-1] + x[1:]) / 2, (y[:-1] + y[1:]) / 2), f)
    mesh = {}
    for n in (12, 24):
        with np.load(folder / f"nonlinear_{n}/native_fields.npz", allow_pickle=False) as a:
            y = a["target"][:, 1]
            ref = interp(a["query_m"][:, :2])
            mesh[str(n)] = float(np.linalg.norm(y - ref) / np.linalg.norm(ref))
    with np.load(folder / "time_640/native_fields.npz", allow_pickle=False) as a:
        ref = a["target"][:, 1]
    time = {}
    for s in (40, 80, 160, 320):
        with np.load(folder / f"time_{s}/native_fields.npz", allow_pickle=False) as a:
            time[str(s)] = float(np.linalg.norm(a["target"][:, 1] - ref) / np.linalg.norm(ref))
    d = {
        "resolutions": results,
        "nonlinear_mesh_relative_to_48": mesh,
        "time_relative_to_640": time,
        "diffusion_observed_order": float(
            np.log2(
                results["diffusion_24"]["analytic_relative_l2"]
                / results["diffusion_48"]["analytic_relative_l2"]
            )
        ),
        "scope": "Separate mathematical controls and refinement. No real social data or locked model selection. Coarse errors retained.",
    }
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
