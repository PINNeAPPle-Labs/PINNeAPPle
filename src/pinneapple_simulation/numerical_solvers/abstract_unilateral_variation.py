"""Dimensionless two-function constrained quadratic minimization.

An independent classroom variational inequality. No physical geometry, equipment,
force units, operational parameters or legacy-case equivalence.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

SEED = 16117


def exact(params, n=64):
    a, b, g, h, d = np.asarray(params, dtype=float)
    x = np.linspace(0, 1, n + 1)
    # Integral of inverse positive affine coefficient.
    c1 = np.log1p(g * x) / (a * g) if g else x / a
    c2 = np.log1p(h * x) / (b * h) if h else x / b
    lam = max(d, 0) / (c1[-1] + c2[-1])
    return np.stack([-lam * c1, lam * c2]), lam


def solve(params, n=64):
    """P1 variational assembly with KKT inequality u2(1)-u1(1)>=d."""
    a, b, g, h, d = np.asarray(params, dtype=float)
    if n < 2 or min(a, b) <= 0 or min(g, h) <= -1:
        raise ValueError("invalid positive coefficient problem")
    x = np.linspace(0, 1, n + 1)
    mid = (x[:-1] + x[1:]) / 2
    coef = np.stack([a * (1 + g * mid), b * (1 + h * mid)])
    k = coef * n
    blocks = []
    rhs = np.zeros(n)
    rhs[-1] = 1
    for row in k:
        K = diags(
            [-row[1:], np.r_[row[:-1] + row[1:], row[-1]], -row[1:]], [-1, 0, 1], format="csc"
        )
        blocks.append((K, spsolve(K, rhs)))
    compliance = sum(v[-1] for _, v in blocks)
    lam = max(d, 0) / compliance
    u = np.stack([np.r_[0, -lam * blocks[0][1]], np.r_[0, lam * blocks[1][1]]])
    slack = float(u[1, -1] - u[0, -1] - d)
    residual = max(
        np.max(np.abs(blocks[0][0] @ u[0, 1:] + lam * rhs)),
        np.max(np.abs(blocks[1][0] @ u[1, 1:] - lam * rhs)),
    )
    energy = float(0.5 * np.sum(k * np.diff(u, axis=1) ** 2))
    exact_u, exact_lam = exact(params, n)
    return dict(
        x=x,
        coef=coef,
        params=np.asarray(params),
        solution=u,
        multiplier=lam,
        slack=slack,
        energy=energy,
        stationarity=float(residual),
        complementarity=abs(lam * slack),
        energy_error=abs(energy - 0.5 * lam * max(d, 0)),
        exact_u=exact_u,
        exact_multiplier=exact_lam,
    )


def study():
    params = [1.3, 0.8, 0.7, -0.4, 0.23]
    return [
        dict(
            n=n,
            rmse=float(np.sqrt(np.mean((r["solution"] - r["exact_u"]) ** 2))),
            multiplier_error=abs(r["multiplier"] - r["exact_multiplier"]),
            stationarity=r["stationarity"],
        )
        for n in (8, 16, 32, 64, 128)
        for r in (solve(params, n),)
    ]
