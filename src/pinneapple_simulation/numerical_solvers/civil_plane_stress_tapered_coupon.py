"""Civil thin plate tapered laboratory tensile coupon; plane-stress Q4."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import spsolve

from .civil_plane_strain_hole import moment, q4_operators


@dataclass(frozen=True)
class ThinCouponConfig:
    length: float = 0.35
    grip_width: float = 0.10
    gauge_ratio: float = 0.65
    thickness: float = 0.002
    E: float = 70e9
    nu: float = 0.28
    traction_pa: float = 1.5e6
    n: int = 8

    def __post_init__(self):
        if not np.isfinite(
            [
                self.length,
                self.grip_width,
                self.gauge_ratio,
                self.thickness,
                self.E,
                self.nu,
                self.traction_pa,
            ]
        ).all() or not (
            0.25 <= self.length <= 0.55
            and 0.07 <= self.grip_width <= 0.16
            and 0.5 <= self.gauge_ratio <= 1.0
            and 0.001 <= self.thickness <= 0.004
            and 20e9 <= self.E <= 220e9
            and 0 <= self.nu <= 0.4
            and 0 <= self.traction_pa <= 3e6
            and isinstance(self.n, int)
            and 4 <= self.n <= 40
        ):
            raise ValueError("Outside ordinary thin civil material coupon scope")


def mesh(c):
    ny = 3 * c.n
    nx = c.n
    eta = np.linspace(0, 1, ny + 1)
    w = c.grip_width * (c.gauge_ratio + (1 - c.gauge_ratio) * np.cos(np.pi * eta) ** 2)
    p = np.stack(
        (
            np.linspace(-0.5, 0.5, nx + 1)[:, None] * w[None, :],
            np.broadcast_to(c.length * eta, (nx + 1, ny + 1)),
        ),
        axis=-1,
    ).reshape(-1, 2)
    ids = np.arange(len(p)).reshape(nx + 1, ny + 1)
    cells = np.column_stack(
        (ids[:-1, :-1].ravel(), ids[1:, :-1].ravel(), ids[1:, 1:].ravel(), ids[:-1, 1:].ravel())
    )
    bottom = np.column_stack((ids[:-1, 0], ids[1:, 0]))
    right = np.column_stack((ids[-1, :-1], ids[-1, 1:]))
    top = np.column_stack((ids[1:, -1][::-1], ids[:-1, -1][::-1]))
    left = np.column_stack((ids[0, 1:][::-1], ids[0, :-1][::-1]))
    edges = np.vstack((bottom, right, top, left))
    tags = np.repeat([1, 0, 2, 0], [nx, ny, nx, ny])
    return p, cells, edges, tags


def material(c):
    factor = c.E / (1 - c.nu**2)
    return factor * np.array([[1, c.nu, 0], [c.nu, 1, 0], [0, 0, (1 - c.nu) / 2]])


def assemble(c):
    p, cells, edges, tags = mesh(c)
    D = material(c)
    K, dofs, Bs, det = q4_operators(p, cells, D, c.thickness)
    f = np.zeros(2 * len(p))
    for edge in edges[tags == 2]:
        length = np.linalg.norm(p[edge[1]] - p[edge[0]])
        f[2 * edge + 1] += c.traction_pa * c.thickness * length / 2
    fixed = (2 * np.unique(edges[tags == 1])[:, None] + np.arange(2)).ravel()
    return p, cells, edges, tags, K, f, fixed, dofs, Bs, det, D


def full_constitutive(c, strain):
    # Plane stress elimination and independent full isotropic 3D reconstruction.
    ezz = -c.nu / (1 - c.nu) * (strain[:, :, 0] + strain[:, :, 1])
    lam = c.E * c.nu / ((1 + c.nu) * (1 - 2 * c.nu))
    mu = c.E / (2 * (1 + c.nu))
    tr = strain[:, :, 0] + strain[:, :, 1] + ezz
    stress = np.stack(
        (
            2 * mu * strain[:, :, 0] + lam * tr,
            2 * mu * strain[:, :, 1] + lam * tr,
            2 * mu * ezz + lam * tr,
            mu * strain[:, :, 2],
        ),
        axis=2,
    )
    return stress, ezz


def solve(c):
    p, cells, edges, tags, K, f, fixed, dofs, Bs, det, D = assemble(c)
    free = np.setdiff1d(np.arange(len(f)), fixed)
    u = np.zeros_like(f)
    u[free] = spsolve(K[free][:, free], f[free])
    strain = np.einsum("egij,ej->egi", Bs, u[dofs])
    planar = strain @ D.T
    stress = np.stack(
        (planar[:, :, 0], planar[:, :, 1], np.zeros_like(planar[:, :, 0]), planar[:, :, 2]), axis=2
    )
    ezz = -c.nu / c.E * (planar[:, :, 0] + planar[:, :, 1])
    return {
        "points": p,
        "cells": cells,
        "boundary_edges": edges,
        "boundary_tags": tags,
        "displacement": u.reshape(-1, 2),
        "strain": strain,
        "stress": stress,
        "epsilon_zz": ezz,
        "applied_force": f.reshape(-1, 2),
        "reaction": (K @ u - f).reshape(-1, 2),
        "fixed_dofs": fixed,
        "gauss_det": det,
    }


def diagnostics(c, u):
    p, cells, edges, tags, K, f, fixed, dofs, Bs, det, D = assemble(c)
    if np.asarray(u).shape != (len(p), 2) or not np.isfinite(u).all():
        raise ValueError("Complete finite thin coupon displacement required")
    flat = u.ravel()
    R = K @ flat - f
    free = np.setdiff1d(np.arange(len(f)), fixed)
    strain = np.einsum("egij,ej->egi", Bs, flat[dofs])
    stress, ezz = full_constitutive(c, strain)
    planar = strain @ D.T
    eng = np.stack((strain[:, :, 0], strain[:, :, 1], ezz, strain[:, :, 2]), axis=2)
    energy = float(0.5 * np.sum(np.sum(eng * stress, axis=2) * det) * c.thickness)
    work = float(0.5 * flat @ f)
    support = np.zeros_like(f)
    support[fixed] = R[fixed]
    total = (support + f).reshape(-1, 2)
    F = f.reshape(-1, 2)
    force = c.traction_pa * c.thickness * c.grip_width
    scale = max(force, 1.0)
    area = c.length * c.grip_width * (1 + c.gauge_ratio) / 2
    top = edges[tags == 2]
    length = np.linalg.norm(p[top[:, 1]] - p[top[:, 0]], axis=1)
    mean_top = float(np.dot(length, u[top, 1].mean(axis=1)) / sum(length))
    return {
        "free_residual_relative": float(np.linalg.norm(R[free]) / scale),
        "force_relative": float(np.linalg.norm(total.sum(axis=0)) / scale),
        "moment_relative": abs(moment(p, total)) / (scale * c.length),
        "fixed_relative": float(
            np.max(abs(flat[fixed])) / max(c.traction_pa * c.length / c.E, 1e-12)
        ),
        "energy_relative": abs(energy - work) / max(abs(energy), abs(work), 1e-12),
        "applied_force_relative": float(np.linalg.norm(F.sum(axis=0) - [0, force]) / scale),
        "applied_moment_relative": abs(moment(p, F)) / (scale * c.length),
        "area_relative": abs(float(det.sum()) - area) / area,
        "sigma_zz_relative": float(np.max(abs(stress[:, :, 2])) / max(c.traction_pa, 1.0)),
        "constitutive_relative": float(
            np.max(abs(planar - stress[:, :, [0, 1, 3]])) / max(c.traction_pa, 1.0)
        ),
        "epsilon_zz_relative": float(
            np.max(abs(ezz + c.nu / c.E * (planar[:, :, 0] + planar[:, :, 1])))
            / max(c.traction_pa / c.E, 1e-12)
        ),
        "mean_top_displacement_m": mean_top,
        "strain_energy_j": energy,
        "work_j": work,
        "max_displacement_m": float(np.max(np.linalg.norm(u, axis=1))),
        "mean_epsilon_zz": float(np.sum(ezz * det) / det.sum()),
        "peak_gauss_sigma_yy_pa": float(np.max(abs(stress[:, :, 1]))),
        "applied_force_n": force,
    }


def audit(c, r):
    p, cells, edges, tags, K, f, fixed, dofs, Bs, det, D = assemble(c)
    for k, val in (
        ("points", p),
        ("cells", cells),
        ("boundary_edges", edges),
        ("boundary_tags", tags),
        ("fixed_dofs", fixed),
        ("gauss_det", det),
        ("applied_force", f.reshape(-1, 2)),
    ):
        if not np.array_equal(r[k], val):
            raise ValueError(f"Archived {k} mismatch")
    u = r["displacement"]
    flat = u.ravel()
    strain = np.einsum("egij,ej->egi", Bs, flat[dofs])
    stress, ezz = full_constitutive(c, strain)
    for k, val in (
        ("strain", strain),
        ("stress", stress),
        ("epsilon_zz", ezz),
        ("reaction", (K @ flat - f).reshape(-1, 2)),
    ):
        if not np.allclose(
            r[k], val, rtol=1e-10, atol=1e-7 if k in ("stress", "reaction") else 1e-14
        ):
            raise ValueError(f"Archived {k} mismatch")
    d = diagnostics(c, u)
    if c.gauge_ratio == 1 and c.nu == 0:
        exact = np.column_stack((np.zeros(len(p)), c.traction_pa * p[:, 1] / c.E))
        d["rectangular_exact_relative"] = float(
            np.linalg.norm(u - exact) / max(np.linalg.norm(exact), 1e-12)
        )
    return d


def affine_patch(c):
    p, cells, edges, tags, K, f, fixed, dofs, Bs, det, D = assemble(c)
    A = np.array([[0.00012, 0.00003], [-0.00002, -0.00005]])
    expected = (p @ A.T).ravel()
    boundary = (2 * np.unique(edges)[:, None] + np.arange(2)).ravel()
    free = np.setdiff1d(np.arange(len(expected)), boundary)
    u = np.zeros_like(expected)
    u[boundary] = expected[boundary]
    u[free] = spsolve(K[free][:, free], -K[free][:, boundary] @ u[boundary])
    strain = np.einsum("egij,ej->egi", Bs, u[dofs])
    actual, zz = full_constitutive(c, strain)
    e = np.array([A[0, 0], A[1, 1], A[0, 1] + A[1, 0]])
    return {
        "displacement_relative": float(np.linalg.norm(u - expected) / np.linalg.norm(expected)),
        "strain_absolute": float(np.max(abs(strain - e))),
        "epsilon_zz_absolute": float(np.max(abs(zz + c.nu / (1 - c.nu) * (e[0] + e[1])))),
        "sigma_zz_pa": float(np.max(abs(actual[:, :, 2]))),
        "interior_nodes": len(free) // 2,
    }
