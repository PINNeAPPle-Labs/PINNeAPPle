"""Pure dimensionless rectangle eigenpair LPM with pair-density invariants."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.abstract_rectangular_eigenvalues import (
    RectEigenConfig,
    analytical,
    audit,
    independent_separable_fd,
    solve,
)

CASE_NAME = "abstract_rectangular_eigenvalues"
FIELDS = {
    "fundamental": "dimensionless",
    "lambda1": "dimensionless",
    "lambda2": "dimensionless",
    "lambda3": "dimensionless",
    "pair_density": "dimensionless",
}


def config_for(g, o):
    return RectEigenConfig(**g, **o)


def geometry(c, r):
    x = r["points"][r["boundary"]]
    n = np.zeros_like(x)
    n[x[:, 0] == 0, 0] = -1
    n[x[:, 0] == c.width, 0] = 1
    n[x[:, 1] == 0, 1] = -1
    n[x[:, 1] == c.actual_height, 1] = 1
    n /= np.linalg.norm(n, axis=1)[:, None]
    return np.column_stack((x, np.zeros(len(x)))), np.column_stack((n, np.zeros(len(n))))


def targets(r):
    u = r["query_eigenvectors"]
    q = r["query"]
    lam = r["eigenvalues"][:3]
    return np.column_stack((q, np.zeros(len(q)))), np.column_stack(
        (u[:, 0], np.tile(lam, (len(u), 1)), u[:, 1] ** 2 + u[:, 2] ** 2)
    )


def native_check(d):
    if (
        max(
            d[k]
            for k in (
                "equation_relative",
                "mass_orthogonality_max",
                "rayleigh_relative",
                "mesh_area_relative",
                "fundamental_sign_violation",
            )
        )
        > 1e-8
    ):
        raise ValueError(f"Abstract eigenproblem native checks failed: {d}")


def simulate_native(g, o, folder, *, config=None):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    native_check(d)
    x, n = geometry(c, r)
    q, y = targets(r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_lpm=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=x,
        normals=n,
        groups=np.zeros(len(x), int),
        abstract_mesh_points=r["points"],
        triangles=r["triangles"],
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle pure dimensionless P1 generalized Dirichlet Laplacian eigensystem",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": "Abstract rectangular domain, homogeneous Dirichlet, first six numerical eigenpairs and analytic sine products. Geometry parameters including height_scale are abstract domains, no physical units, frequency conversion, equipment, driven problem, propagation or application.",
                "representation": "All actual numerical eigenvectors, eigenvalues and mesh; model labels fundamental, ordered first three eigenvalues and invariant second/third pair density. LPM coordinate keys named *_m by generic interface but contain dimensionless numerical coordinates only.",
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
        r = {k: a[k] for k in a.files if k not in ("query_lpm", "target")}
        q2, y = targets(r)
        if (
            not np.array_equal(a["query_lpm"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-6)
        ):
            raise ValueError("Abstract eigenproblem archive mismatch")
        d = audit(c, r)
        native_check(d)
        return d


def predicted_ledger(c, p):
    p = np.asarray(p, float).reshape(29, 29, 5)
    u = p[..., 0]
    lam = p[..., 1:4]
    density = p[..., 4]
    weights = np.ones(29)
    weights[[0, -1]] = 0.5
    w = weights[:, None] * weights[None, :] * c.width * c.actual_height / 28**2
    scale = max(np.max(abs(u)), 1.0)
    boundary = np.r_[u[0], u[-1], u[:, 0], u[:, -1]]
    den_boundary = np.r_[density[0], density[-1], density[:, 0], density[:, -1]]
    m = float(np.sum(w * u * u))
    ux, uy = np.gradient(u, c.width / 28, c.actual_height / 28)
    ray = float(np.sum(w * (ux * ux + uy * uy)) / max(m, 1e-12))
    lm = lam.mean(axis=(0, 1))
    norm = max(abs(lm).max(), 1.0)
    return {
        "fundamental_sign_scaled": float(max(0.0, -u.min()) / scale),
        "fundamental_boundary_scaled": float(np.max(abs(boundary)) / scale),
        "fundamental_norm_error": float(abs(m - 1)),
        "pair_density_negative_scaled": float(
            max(0.0, -density.min()) / max(np.max(abs(density)), 1.0)
        ),
        "pair_boundary_scaled": float(np.max(abs(den_boundary)) / max(np.max(abs(density)), 1.0)),
        "pair_density_norm_error": float(abs(np.sum(w * density) - 2) / 2),
        "eigenvalue_nonconstant_scaled": float(np.max(abs(lam - lm)) / norm),
        "eigenvalue_negative_scaled": float(max(0.0, -lam.min()) / norm),
        "eigenvalue_order_scaled": float(max(0.0, -np.diff(lam, axis=-1).min()) / norm),
        "fundamental_rayleigh_relative": float(abs(ray - lm[0]) / max(abs(lm[0]), 1.0)),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Pure dimensionless rectangular Dirichlet Laplacian eigenproblem",
        domain="academic mathematical eigenproblem",
        fields=FIELDS,
        field_scale=(2.0, 20.0, 50.0, 50.0, 4.0),
        characteristic_length_m=1.0,
        tolerance=0.1,
        geometry_params={"width": (0.9, 1.1), "height": (0.9, 1.1)},
        operating_params={"height_scale": (0.95, 1.05)},
        reference={
            "name": "Native P1 generalized Laplacian eigenproblem and analytic dimensionless sine-products",
            "implements": "solver",
            "provenance": "Abstract rectangle geometry; height_scale varies the mathematical domain, not physical operation.",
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
    c = RectEigenConfig()
    out = {}
    for name, base in (("square", c), ("rectangle", replace(c, width=1.08, height=0.94))):
        for lab, n in (("coarse", 12), ("medium", 24), ("fine", 48)):
            conf = replace(base, nx=n, ny=n)
            _, _, q, y = simulate_native({}, {}, folder / f"{name}_{lab}", config=conf)
            d = audit_native(
                folder / f"{name}_{lab}" / "native_fields.npz", {}, {}, q, y, config=conf
            )
            exact, _ = analytical(conf)
            fd = independent_separable_fd(conf)
            d["independent_fd_eigenvalue_max_relative"] = float(np.max(abs(fd - exact) / exact))
            d["independent_fd_eigenvalue_first_relative"] = float(abs(fd[0] - exact[0]) / exact[0])
            out[f"{name}_{lab}"] = d
    data = {
        "resolutions": out,
        "scope": "Pure dimensionless rectangle. Analytic exact sine eigenpairs and independent separable finite-difference eigenvalues. Second/third pair checked as a basis-invariant subspace/density, not an arbitrary individual orientation.",
    }
    (folder / "results.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    return data
