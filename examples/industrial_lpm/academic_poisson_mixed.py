"""Mathematical mixed-boundary Poisson native grouped campaign."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.academic_poisson_mixed import (
    PoissonConfig,
    audit,
    axes,
    diagnostics,
    solve,
)

CASE_NAME = "academic_poisson_mixed"
FIELDS = {"scalar": "dimensionless"}
ALIASES = (
    "pde:poisson_2d",
    "manufactured:fdm_poisson_2d",
    "crossframework:poisson",
    "arena:poisson_2d",
    "dataset_case:poisson_2d",
    "pinn_validation:poisson_2d",
)


def config_for(g, o):
    return PoissonConfig(**g, **o)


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
    x, y = r["x_edges"], r["y_edges"]
    xx, yy = np.meshgrid((x[:-1] + x[1:]) / 2, (y[:-1] + y[1:]) / 2, indexing="ij")
    return np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size))), r["potential"].reshape(
        -1, 1
    )


def native_check(d):
    for k, tol in (
        ("analytic_relative_l2", 0.005),
        ("source_integral_relative", 1e-6),
        ("local_flux_relative", 1e-10),
        ("global_flux_relative", 1e-10),
        ("energy_identity_relative", 1e-10),
        ("prescribed_neumann_error", 1e-12),
    ):
        if d[k] > tol:
            raise ValueError(f"Native mathematical Poisson {k}={d[k]} exceeds {tol}")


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
        "Sparse cell-centred finite-volume Poisson solve complete.\n"
        + json.dumps(d, indent=2, allow_nan=False)
        + "\n"
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "Native conservative cell-centred 2D FV sparse direct, integrated Gauss source",
                "configuration": asdict(c),
                "diagnostics": d,
                "production_approved": False,
                "scope": "Dimensionless mathematical rectangle, explicit -Delta u=f, outward flux=-grad u dot n. Mixed x Dirichlet and y Neumann; all-Dirichlet control. Legacy compiler Delta u=f uses opposite sign to native FDM/MMS/dataset. No changes to aliases or source semantics.",
                "representation": "Actual cell edges/centers, potential, source integral, boundary data and signed face flux. Dimensionless x/y (generic *_m names only), z=0 display embedding. No physical CAD.",
                "licence": "Apache-2.0",
                "aliases": ALIASES,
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
            raise ValueError("Native mathematical Poisson archive mismatch")
        d = audit(c, r)
        if screen:
            native_check(d)
        return d


def predicted_ledger(c, q, pred):
    x, y = axes(c)
    xx, yy = np.meshgrid((x[:-1] + x[1:]) / 2, (y[:-1] + y[1:]) / 2, indexing="ij")
    expected = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))
    if np.asarray(pred).shape != (xx.size, 1) or not np.allclose(q, expected, rtol=1e-6, atol=1e-8):
        raise ValueError("Complete native mathematical cell-centre query required")
    # Physical check conditional on known original boundary data, not
    # learned boundary traces (the model predicts cell centres only).
    return diagnostics(c, np.asarray(pred).reshape(c.n, c.n))


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Academic mixed-boundary manufactured Poisson rectangle",
        domain="pure mathematical 2D elliptic PDE",
        fields=FIELDS,
        field_scale=(1.0,),
        characteristic_length_m=1.0,
        tolerance=0.1,
        geometry_params={"Lx": (0.85, 1.4), "Ly": (0.85, 1.4)},
        operating_params={
            "amplitude": (0.6, 1.15),
            "harmonic": (-0.25, 0.3),
            "curvature": (-0.2, 0.3),
            "offset": (-0.15, 0.2),
            "contrast": (-0.2, 0.2),
        },
        reference={
            "name": "Native conservative cell-centred FV Poisson, independent exact source/solution",
            "implements": "solver",
            "provenance": "Pure mathematical domain/field and explicit sign convention, deduplicated Poisson family; no external data.",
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
    c = PoissonConfig()
    legacy = PoissonConfig(
        Lx=1, Ly=1, amplitude=1, harmonic=0, curvature=0, offset=0, contrast=0, mode="dirichlet"
    )
    cases = {f"mixed_{n}": replace(c, n=n) for n in (8, 16, 32, 64)}
    cases.update({f"legacy_{n}": replace(legacy, n=n) for n in (8, 16, 32, 64)})
    cases.update({f"dirichlet_{n}": replace(legacy, harmonic=0.25, n=n) for n in (8, 16, 32, 64)})
    cases["negative_source_lift"] = replace(c, curvature=-0.3, n=48)
    cases["rectangular"] = replace(c, Lx=1.5, Ly=0.8, n=48)
    cases["reversed_harmonic"] = replace(c, harmonic=-0.3, n=48)
    res = {}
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
        res[label] = d
    orders = {
        k: [
            float(
                np.log2(
                    res[f"{k}_{n}"]["analytic_relative_l2"]
                    / res[f"{k}_{n * 2}"]["analytic_relative_l2"]
                )
            )
            for n in (8, 16, 32)
        ]
        for k in ("mixed", "dirichlet")
    }
    d = {
        "resolutions": res,
        "observed_orders": orders,
        "scope": "Separate numerical convergence and sign/boundary/parameter tests. Legacy sine control not a duplicate dataset; coarse gate failures preserved. No locked selection.",
    }
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
