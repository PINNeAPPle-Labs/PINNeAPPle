"""Civil stationary annular coupling laboratory coupon, mapped Q1 elasticity."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from .civil_static_elasticity_coupon import constitutive


@dataclass(frozen=True)
class TorsionConfig:
    inner: float = 0.02
    outer: float = 0.045
    length: float = 0.24
    E: float = 70e9
    nu: float = 0.28
    torque: float = 25.0
    axial_force: float = 200.0
    nr: int = 2
    nt: int = 24
    nz: int = 6

    def __post_init__(self):
        if (
            not np.isfinite(
                [
                    self.inner,
                    self.outer,
                    self.length,
                    self.E,
                    self.nu,
                    self.torque,
                    self.axial_force,
                ]
            ).all()
            or not (
                0.015 <= self.inner <= 0.035
                and 0.035 <= self.outer <= 0.065
                and self.inner < 0.8 * self.outer
                and 0.18 <= self.length <= 0.40
                and 20e9 <= self.E <= 220e9
                and 0 <= self.nu <= 0.4
                and 0 <= self.torque <= 80
                and 0 <= self.axial_force <= 600
            )
            or not all(isinstance(v, int) and 2 <= v <= 48 for v in (self.nr, self.nt, self.nz))
            or self.nt < 8
            or self.nt % 4
        ):
            raise ValueError("Outside ordinary civil static material coupling scope")


def mesh(c):
    r = np.linspace(c.inner, c.outer, c.nr + 1)
    th = 2 * np.pi * np.arange(c.nt) / c.nt
    z = np.linspace(0, c.length, c.nz + 1)
    rr, tt, zz = np.meshgrid(r, th, z, indexing="ij")
    p = np.stack((rr * np.cos(tt), rr * np.sin(tt), zz), axis=-1).reshape(-1, 3)
    ids = np.arange(len(p)).reshape(c.nr + 1, c.nt, c.nz + 1)
    cells = np.column_stack(
        [
            np.roll(ids[i : i + c.nr, :, k : k + c.nz], -j, axis=1).ravel()
            for i, j, k in product((0, 1), repeat=3)
        ]
    )
    top = np.column_stack(
        [
            np.roll(ids[i : i + c.nr, :, -1], -j, axis=1).ravel()
            for i, j in product((0, 1), repeat=2)
        ]
    )
    return p, cells, ids, top


def operators(p, cells, D):
    signs = np.array(list(product((-1.0, 1.0), repeat=3)))
    xyz = p[cells]
    Bs = []
    ds = []
    for xi in product((-1 / np.sqrt(3), 1 / np.sqrt(3)), repeat=3):
        der = np.empty((8, 3))
        for a in range(3):
            j = [i for i in range(3) if i != a]
            der[:, a] = signs[:, a] * np.prod(1 + signs[:, j] * np.asarray(xi)[j], axis=1) / 8
        J = np.einsum("ia,eib->eab", der, xyz)
        det = np.linalg.det(J)
        if det.min() <= 0:
            raise ValueError("Inverted annular hexahedral mesh")
        grad = np.einsum("ia,eab->eib", der, np.linalg.inv(J).transpose(0, 2, 1))
        B = np.zeros((len(cells), 6, 24))
        B[:, 0, 0::3] = grad[:, :, 0]
        B[:, 1, 1::3] = grad[:, :, 1]
        B[:, 2, 2::3] = grad[:, :, 2]
        B[:, 3, 0::3] = grad[:, :, 1]
        B[:, 3, 1::3] = grad[:, :, 0]
        B[:, 4, 1::3] = grad[:, :, 2]
        B[:, 4, 2::3] = grad[:, :, 1]
        B[:, 5, 0::3] = grad[:, :, 2]
        B[:, 5, 2::3] = grad[:, :, 0]
        Bs.append(B)
        ds.append(det)
    Bs = np.stack(Bs, axis=1)
    det = np.stack(ds, axis=1)
    ke = np.einsum("egia,ij,egjb,eg->eab", Bs, D, Bs, det)
    dofs = (3 * cells[:, :, None] + np.arange(3)).reshape(len(cells), 24)
    K = coo_matrix(
        (ke.ravel(), (np.repeat(dofs, 24, axis=1).ravel(), np.tile(dofs, (1, 24)).ravel())),
        shape=(3 * len(p), 3 * len(p)),
    ).tocsr()
    return K, dofs, Bs, det


def face_load(c, p, top):
    xy = p[top, :2]
    signs = np.array(list(product((-1.0, 1.0), repeat=2)))
    records = []
    area = 0.0
    polar = 0.0
    for xi, eta in product((-1 / np.sqrt(3), 1 / np.sqrt(3)), repeat=2):
        N = (1 + signs[:, 0] * xi) * (1 + signs[:, 1] * eta) / 4
        der = (
            np.column_stack(
                (signs[:, 0] * (1 + signs[:, 1] * eta), signs[:, 1] * (1 + signs[:, 0] * xi))
            )
            / 4
        )
        J = np.einsum("ia,eib->eab", der, xy)
        det = np.linalg.det(J)
        if det.min() <= 0:
            raise ValueError("Inverted annular top face")
        q = np.einsum("i,eij->ej", N, xy)
        area += float(det.sum())
        polar += float(np.sum(det * np.sum(q * q, axis=1)))
        records.append((N, det, q))
    f = np.zeros((len(p), 3))
    for N, det, q in records:
        traction = np.column_stack(
            (
                -c.torque / polar * q[:, 1],
                c.torque / polar * q[:, 0],
                np.full(len(q), c.axial_force / area),
            )
        )
        for i in range(4):
            np.add.at(f, top[:, i], N[i] * det[:, None] * traction)
    return f.ravel(), area, polar


def assemble(c):
    p, cells, ids, top = mesh(c)
    D = constitutive(c)
    K, dofs, Bs, det = operators(p, cells, D)
    f, area, polar = face_load(c, p, top)
    fixed = (3 * ids[:, :, 0].ravel()[:, None] + np.arange(3)).ravel()
    return p, cells, ids, top, K, dofs, Bs, det, D, f, fixed, area, polar


def solve(c):
    p, cells, ids, top, K, dofs, Bs, det, D, f, fixed, area, polar = assemble(c)
    free = np.setdiff1d(np.arange(len(f)), fixed)
    u = np.zeros_like(f)
    u[free] = spsolve(K[free][:, free], f[free])
    strain = np.einsum("egij,ej->egi", Bs, u[dofs])
    return {
        "points": p,
        "cells": cells,
        "top_faces": top,
        "displacement": u.reshape(-1, 3),
        "strain": strain,
        "stress": strain @ D.T,
        "applied_force": f.reshape(-1, 3),
        "reaction": (K @ u - f).reshape(-1, 3),
        "fixed_dofs": fixed,
        "gauss_det": det,
    }


def diagnostics(c, u):
    p, cells, ids, top, K, dofs, Bs, det, D, f, fixed, area, polar = assemble(c)
    if np.asarray(u).shape != (len(p), 3) or not np.isfinite(u).all():
        raise ValueError("Complete finite annular displacement required")
    flat = u.ravel()
    R = K @ flat - f
    free = np.setdiff1d(np.arange(len(f)), fixed)
    strain = np.einsum("egij,ej->egi", Bs, flat[dofs])
    tr = strain[:, :, :3].sum(axis=2)
    lam = c.E * c.nu / ((1 + c.nu) * (1 - 2 * c.nu))
    mu = c.E / (2 * (1 + c.nu))
    energy = float(
        np.sum(
            (
                0.5 * lam * tr**2
                + mu * np.sum(strain[:, :, :3] ** 2, axis=2)
                + 0.5 * mu * np.sum(strain[:, :, 3:] ** 2, axis=2)
            )
            * det
        )
    )
    work = float(0.5 * flat @ f)
    support = np.zeros_like(f)
    support[fixed] = R[fixed]
    F = f.reshape(-1, 3)
    total = (support + f).reshape(-1, 3)
    force_scale = max(c.axial_force, c.torque / c.outer, 1.0)
    moment_scale = max(c.torque, force_scale * c.outer, 1.0)
    circular_A = np.pi * (c.outer**2 - c.inner**2)
    circular_J = np.pi / 2 * (c.outer**4 - c.inner**4)
    topids = ids[:, :, -1].ravel()
    x, y = p[topids, :2].T
    theta = float(np.sum(-y * u[topids, 0] + x * u[topids, 1]) / np.sum(x * x + y * y))
    exact_theta = c.torque * c.length / (mu * circular_J)
    d = {
        "free_residual_relative": float(np.linalg.norm(R[free]) / force_scale),
        "force_relative": float(np.linalg.norm(total.sum(axis=0)) / force_scale),
        "moment_relative": float(np.linalg.norm(np.cross(p, total).sum(axis=0)) / moment_scale),
        "applied_force_relative": float(
            np.linalg.norm(F.sum(axis=0) - [0, 0, c.axial_force]) / force_scale
        ),
        "applied_moment_relative": float(
            np.linalg.norm(np.cross(p, F).sum(axis=0) - [0, 0, c.torque]) / moment_scale
        ),
        "fixed_relative": float(
            np.max(abs(flat[fixed]))
            / max(
                abs(exact_theta * c.outer),
                abs(c.axial_force * c.length / (c.E * circular_A)),
                1e-12,
            )
        ),
        "energy_relative": abs(energy - work) / max(abs(energy), abs(work), 1e-12),
        "volume_relative": abs(float(det.sum()) - area * c.length) / (area * c.length),
        "area_circle_relative": abs(area - circular_A) / circular_A,
        "polar_circle_relative": abs(polar - circular_J) / circular_J,
        "tip_twist_rad": theta,
        "analytic_twist_rad": exact_theta,
        "twist_relative": abs(theta - exact_theta) / max(abs(exact_theta), 1e-12),
        "mean_axial_displacement_m": float(np.mean(u[topids, 2])),
        "strain_energy_j": energy,
        "work_j": work,
    }
    if c.axial_force == 0 or c.nu == 0:
        twist_per_length = c.torque / (mu * circular_J)
        expected = np.column_stack(
            (
                -twist_per_length * p[:, 1] * p[:, 2],
                twist_per_length * p[:, 0] * p[:, 2],
                c.axial_force * p[:, 2] / (c.E * circular_A),
            )
        )
        d["circular_solution_relative_l2"] = float(
            np.linalg.norm(u - expected) / max(np.linalg.norm(expected), 1e-12)
        )
    return d


def audit(c, r):
    p, cells, ids, top, K, dofs, Bs, det, D, f, fixed, area, polar = assemble(c)
    for key, val in (
        ("points", p),
        ("cells", cells),
        ("top_faces", top),
        ("applied_force", f.reshape(-1, 3)),
        ("fixed_dofs", fixed),
        ("gauss_det", det),
    ):
        if not np.array_equal(r[key], val):
            raise ValueError(f"Archived {key} mismatch")
    u = r["displacement"]
    flat = u.ravel()
    strain = np.einsum("egij,ej->egi", Bs, flat[dofs])
    lam = c.E * c.nu / ((1 + c.nu) * (1 - 2 * c.nu))
    mu = c.E / (2 * (1 + c.nu))
    stress = np.empty_like(strain)
    stress[:, :, :3] = 2 * mu * strain[:, :, :3] + lam * strain[:, :, :3].sum(axis=2)[:, :, None]
    stress[:, :, 3:] = mu * strain[:, :, 3:]
    for key, val in (
        ("strain", strain),
        ("stress", stress),
        ("reaction", (K @ flat - f).reshape(-1, 3)),
    ):
        if not np.allclose(r[key], val, rtol=1e-10, atol=1e-7 if key != "strain" else 1e-14):
            raise ValueError(f"Archived {key} mismatch")
    return diagnostics(c, u)
