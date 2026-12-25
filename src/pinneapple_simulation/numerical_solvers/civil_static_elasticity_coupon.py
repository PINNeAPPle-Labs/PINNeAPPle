"""Civil static rectangular material coupon, small-strain isotropic linear elasticity."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class CouponConfig:
    width: float = 0.12
    depth: float = 0.1
    length: float = 0.6
    E: float = 70e9
    nu: float = 0.26
    pressure: float = 2e6
    nx: int = 4
    ny: int = 4
    nz: int = 12

    def __post_init__(self):
        if (
            not np.isfinite(
                [self.width, self.depth, self.length, self.E, self.nu, self.pressure]
            ).all()
            or not (
                0.06 <= self.width <= 0.25
                and 0.06 <= self.depth <= 0.25
                and 0.3 <= self.length <= 1.2
                and 20e9 <= self.E <= 220e9
                and 0 <= self.nu < 0.45
                and 0 <= self.pressure <= 5e6
            )
            or not all(isinstance(n, int) and 2 <= n <= 48 for n in (self.nx, self.ny, self.nz))
        ):
            raise ValueError("Invalid static material coupon")


def mesh(c):
    x = np.linspace(-c.width / 2, c.width / 2, c.nx + 1)
    y = np.linspace(-c.depth / 2, c.depth / 2, c.ny + 1)
    z = np.linspace(0, c.length, c.nz + 1)
    p = np.stack(np.meshgrid(x, y, z, indexing="ij"), axis=-1).reshape(-1, 3)
    ids = np.arange(len(p)).reshape(c.nx + 1, c.ny + 1, c.nz + 1)
    # Tensor-product ordering matches natural signs.
    cells = np.stack(
        [
            ids[i : c.nx + i, j : c.ny + j, k : c.nz + k].ravel()
            for i, j, k in product((0, 1), repeat=3)
        ],
        axis=1,
    )
    return p, cells, ids


def constitutive(c):
    lam = c.E * c.nu / ((1 + c.nu) * (1 - 2 * c.nu))
    mu = c.E / (2 * (1 + c.nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[np.arange(3), np.arange(3)] += 2 * mu
    D[3:, 3:] = np.eye(3) * mu
    return D


def shape_b(c, xi):
    signs = np.array(list(product((-1, 1), repeat=3)))
    h = np.array([c.width / c.nx, c.depth / c.ny, c.length / c.nz])
    der = np.empty((8, 3))
    for a in range(3):
        rest = [j for j in range(3) if j != a]
        der[:, a] = (
            signs[:, a] * np.prod(1 + signs[:, rest] * np.asarray(xi)[rest], axis=1) / 8 * 2 / h[a]
        )
    B = np.zeros((6, 24))
    B[0, 0::3] = der[:, 0]
    B[1, 1::3] = der[:, 1]
    B[2, 2::3] = der[:, 2]
    B[3, 0::3] = der[:, 1]
    B[3, 1::3] = der[:, 0]
    B[4, 1::3] = der[:, 2]
    B[4, 2::3] = der[:, 1]
    B[5, 0::3] = der[:, 2]
    B[5, 2::3] = der[:, 0]
    return B


def assemble(c):
    p, cells, ids = mesh(c)
    D = constitutive(c)
    det = c.width * c.depth * c.length / (8 * c.nx * c.ny * c.nz)
    Bs = np.array([shape_b(c, v) for v in product((-1 / np.sqrt(3), 1 / np.sqrt(3)), repeat=3)])
    ke = sum(B.T @ D @ B * det for B in Bs)
    dofs = (3 * cells[:, :, None] + np.arange(3)).reshape(len(cells), 24)
    K = coo_matrix(
        (
            np.tile(ke.ravel(), len(cells)),
            (np.repeat(dofs, 24, axis=1).ravel(), np.tile(dofs, (1, 24)).ravel()),
        ),
        shape=(3 * len(p), 3 * len(p)),
    ).tocsr()
    f = np.zeros(3 * len(p))
    # Exact consistent face traction for Q1 face, no point-load approximation.
    patch = c.width * c.depth / (c.nx * c.ny)
    for i, j in product(range(c.nx), range(c.ny)):
        nodes = ids[i : i + 2, j : j + 2, -1].ravel()
        f[3 * nodes + 2] -= c.pressure * patch / 4
    fix = (3 * ids[:, :, 0].ravel()[:, None] + np.arange(3)).ravel()
    return p, cells, ids, K, f, fix, dofs, Bs, det, D


def solve(c):
    p, cells, ids, K, f, fix, dofs, Bs, det, D = assemble(c)
    free = np.setdiff1d(np.arange(len(f)), fix)
    u = np.zeros_like(f)
    u[free] = spsolve(K[free][:, free], f[free])
    strain = np.einsum("gij,ej->egi", Bs, u[dofs])
    stress = strain @ D.T
    return {
        "points": p,
        "cells": cells,
        "displacement": u.reshape(-1, 3),
        "strain": strain,
        "stress": stress,
        "reaction": (K @ u - f).reshape(-1, 3),
    }


def diagnostics(c, u):
    p, cells, ids, K, f, fix, dofs, Bs, det, D = assemble(c)
    u = np.asarray(u)
    if u.shape != (len(p), 3) or not np.isfinite(u).all():
        raise ValueError("Complete finite displacement required")
    flat = u.ravel()
    reaction = K @ flat - f
    free = np.setdiff1d(np.arange(len(f)), fix)
    strain = np.einsum("gij,ej->egi", Bs, flat[dofs])
    stress = strain @ D.T
    elastic_energy = float(0.5 * np.sum(strain * stress) * det)
    work = float(0.5 * flat @ f)
    scale = max(c.pressure * c.width * c.depth, 1.0)
    fixed_reactions = np.zeros_like(f)
    fixed_reactions[fix] = reaction[fix]
    force = (fixed_reactions + f).reshape(-1, 3)
    moment = np.cross(p, force).sum(axis=0)
    # Independently evaluate compliance and mean axial strain on top and total volume.
    tip = float(-np.mean(u[ids[:, :, -1].ravel(), 2]))
    exact_tip = c.pressure * c.length / c.E
    return {
        "free_residual_relative": float(np.linalg.norm(reaction[free]) / scale),
        "force_relative": float(np.linalg.norm(force.sum(axis=0)) / scale),
        "moment_relative": float(np.linalg.norm(moment) / (scale * c.length)),
        "fixed_relative": float(np.max(abs(flat[fix])) / max(exact_tip, 1e-12)),
        "energy_relative": abs(elastic_energy - work) / max(abs(elastic_energy), abs(work), 1e-12),
        "constitutive_energy_j": elastic_energy,
        "work_j": work,
        "mean_top_compression_m": tip,
        "axial_compliance_ratio": tip / max(exact_tip, 1e-12),
        "volume_mean_sigma_zz_pa": float(stress[:, :, 2].mean()),
        "mean_axial_stress_relative": abs(float(stress[:, :, 2].mean()) + c.pressure)
        / max(c.pressure, 1.0),
        "maximum_displacement_m": float(np.max(np.linalg.norm(u, axis=1))),
    }


def audit(c, r):
    p, cells, ids, K, f, fix, dofs, Bs, det, D = assemble(c)
    u = np.asarray(r["displacement"])
    if not np.array_equal(r["points"], p) or not np.array_equal(r["cells"], cells):
        raise ValueError("Archived mesh mismatch")
    flat = u.ravel()
    strain = np.einsum("gij,ej->egi", Bs, flat[dofs])
    # Independent normal Lamé + engineering shear constitutive calculation.
    mu = c.E / (2 * (1 + c.nu))
    lam = c.E * c.nu / ((1 + c.nu) * (1 - 2 * c.nu))
    stress = np.empty_like(strain)
    stress[:, :, :3] = 2 * mu * strain[:, :, :3] + lam * strain[:, :, :3].sum(axis=2)[:, :, None]
    stress[:, :, 3:] = mu * strain[:, :, 3:]
    d = diagnostics(c, u)
    for k, expected in (
        ("strain", strain),
        ("stress", stress),
        ("reaction", (K @ flat - f).reshape(-1, 3)),
    ):
        if not np.allclose(r[k], expected, rtol=1e-10, atol=1e-8 if k != "strain" else 1e-14):
            raise ValueError(f"Archived {k} mismatch")
    if c.nu == 0:
        exact = np.zeros_like(u)
        exact[:, 2] = -c.pressure * p[:, 2] / c.E
        d["affine_relative_l2"] = float(
            np.linalg.norm(u - exact) / max(np.linalg.norm(exact), 1e-12)
        )
    return d
