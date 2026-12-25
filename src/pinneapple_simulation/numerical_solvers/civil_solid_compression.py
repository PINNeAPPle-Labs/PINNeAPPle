"""Civil solid cylindrical material compression coupon; axisymmetric Q4 FE.

Only unpressurized stationary solid material laboratory specimens. No bore,
pressure equipment, fracture, weapon or load-to-failure analysis.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

LIMITATIONS = (
    "Stationary civilian solid cylindrical material compression coupon, homogeneous "
    "isotropic small-strain elasticity, ideal frictionless flat support, prescribed "
    "smooth compressive top traction and free lateral surface. No contact tool, "
    "plasticity, damage/fracture, pressurized cavity, structural rating or experimental "
    "material qualification. Nodal stress is volume-weighted Gauss-average recovery; "
    "local pointwise traction accuracy is mesh-dependent."
)


@dataclass(frozen=True)
class CivilCompressionConfig:
    radius_m: float = 0.025
    height_m: float = 0.045
    young_pa: float = 3e9
    poisson: float = 0.32
    pressure_pa: float = 1e6
    profile: float = 0.25
    nr: int = 12
    nz: int = 16

    def validate(self):
        if not np.isfinite(
            [
                self.radius_m,
                self.height_m,
                self.young_pa,
                self.poisson,
                self.pressure_pa,
                self.profile,
            ]
        ).all():
            raise ValueError("finite civil coupon parameters required")
        if not (
            0.01 <= self.radius_m <= 0.06
            and 0.01 <= self.height_m <= 0.12
            and 1e8 <= self.young_pa <= 1e11
            and 0.05 <= self.poisson < 0.45
            and 0 < self.pressure_pa <= 5e6
            and abs(self.profile) <= 0.5
            and self.pressure_pa / self.young_pa <= 0.005
        ):
            raise ValueError("outside benign small-strain compression domain")
        if not all(isinstance(v, int) and 2 <= v <= 120 for v in (self.nr, self.nz)):
            raise ValueError("unsupported mesh")


def mesh(c):
    c.validate()
    r, z = np.meshgrid(
        np.linspace(0, c.radius_m, c.nr + 1), np.linspace(0, c.height_m, c.nz + 1), indexing="ij"
    )
    nodes = np.column_stack([r.ravel(), z.ravel()])
    i, j = np.meshgrid(np.arange(c.nr), np.arange(c.nz), indexing="ij")
    a = (i * (c.nz + 1) + j).ravel()
    e = np.column_stack([a, a + c.nz + 1, a + c.nz + 2, a + 1])
    return nodes, e


def constitutive(c):
    la = c.young_pa * c.poisson / ((1 + c.poisson) * (1 - 2 * c.poisson))
    mu = c.young_pa / (2 * (1 + c.poisson))
    d = np.zeros((4, 4))
    d[:3, :3] = la
    d[np.arange(3), np.arange(3)] += 2 * mu
    d[3, 3] = mu
    return d


def pressure(c, r):
    return c.pressure_pa * (1 + c.profile * (1 - 2 * (r / c.radius_m) ** 2))


def shape(xi, eta):
    n = 0.25 * np.array(
        [(1 - xi) * (1 - eta), (1 + xi) * (1 - eta), (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)]
    )
    d = 0.25 * np.array(
        [
            [-(1 - eta), -(1 - xi)],
            [(1 - eta), -(1 + xi)],
            [(1 + eta), (1 + xi)],
            [-(1 + eta), (1 - xi)],
        ]
    )
    return n, d


def operators(c):
    nodes, e = mesh(c)
    x = nodes[e]
    d = constitutive(c)
    nels = len(e)
    bmat = []
    weights = []
    positions = []
    ke = np.zeros((nels, 8, 8))
    # Three Gauss points per direction: accurate radial hoop energy and exact
    # polynomial applied traction, without evaluating strain at r=0.
    gp, gw = np.polynomial.legendre.leggauss(3)
    for i, xi in enumerate(gp):
        for j, eta in enumerate(gp):
            n, dn = shape(xi, eta)
            J = np.einsum("ai,maj->mij", dn, x)
            r = np.einsum("a,ma->m", n, x[:, :, 0])
            dz = np.linalg.det(J)
            if min(r) <= 0 or min(dz) <= 0:
                raise ValueError("invalid meridian Jacobian or radius")
            grad = np.einsum("mij,aj->mai", np.linalg.inv(J), dn)
            b = np.zeros((nels, 4, 8))
            b[:, 0, 0::2] = grad[:, :, 0]
            b[:, 1, 1::2] = grad[:, :, 1]
            b[:, 2, 0::2] = n[None, :] / r[:, None]
            b[:, 3, 0::2] = grad[:, :, 1]
            b[:, 3, 1::2] = grad[:, :, 0]
            w = 2 * np.pi * r * dz * gw[i] * gw[j]
            bmat.append(b)
            weights.append(w)
            positions.append(np.einsum("a,mai->mi", n, x))
            ke += np.einsum("mki,kl,mlj,m->mij", b, d, b, w)
    bmat = np.stack(bmat, axis=1)
    weights = np.stack(weights, axis=1)
    positions = np.stack(positions, axis=1)
    dofs = (2 * e[:, :, None] + np.arange(2)).reshape(-1, 8)
    k = coo_matrix(
        (ke.ravel(), (np.repeat(dofs, 8, axis=1).ravel(), np.tile(dofs, (1, 8)).ravel())),
        shape=(2 * len(nodes), 2 * len(nodes)),
    ).tocsr()
    f = np.zeros((len(nodes), 2))
    edge = np.arange(c.nr + 1) * (c.nz + 1) + c.nz
    for a, b in zip(edge[:-1], edge[1:], strict=True):
        ra, rb = nodes[[a, b], 0]
        for xi, w in zip(gp, gw, strict=True):
            N = np.array([(1 - xi) / 2, (1 + xi) / 2])
            r = N @ nodes[[a, b], 0]
            f[[a, b], 1] -= N * pressure(c, r) * 2 * np.pi * r * (rb - ra) / 2 * w
    fixed = np.unique(
        np.r_[2 * np.flatnonzero(nodes[:, 0] == 0), 2 * np.flatnonzero(nodes[:, 1] == 0) + 1]
    )
    return nodes, e, bmat, weights, positions, k, f, fixed


def recovery(c, ops, u):
    nodes, e, b, w, _, _, _, _ = ops
    eps = np.einsum("mgij,mj->mgi", b, u[e].reshape(-1, 8))
    stress = eps @ constitutive(c).T
    # Element-average stress, weighted by true three-dimensional volume;
    # nodal recovery is averaging, not exact boundary or interface stress.
    integ = np.sum(stress * w[:, :, None], axis=1)
    accum = np.zeros((len(nodes), 4))
    v = np.zeros(len(nodes))
    np.add.at(accum, e, np.broadcast_to(integ[:, None, :], (len(e), 4, 4)))
    np.add.at(v, e, np.broadcast_to(w.sum(1)[:, None], e.shape))
    return eps, stress, accum / v[:, None]


def solve(c):
    ops = operators(c)
    nodes, e, _, w, pos, k, f, fixed = ops
    free = np.setdiff1d(np.arange(2 * len(nodes)), fixed)
    u = np.zeros(2 * len(nodes))
    u[free] = spsolve(k[free][:, free], f.ravel()[free])
    u = u.reshape(-1, 2)
    eps, s, sn = recovery(c, ops, u)
    return {
        "nodes_rz_m": nodes,
        "elements": e,
        "displacement_m": u,
        "gauss_strain": eps,
        "gauss_stress_pa": s,
        "nodal_stress_pa": sn,
        "gauss_weights_m3": w,
        "gauss_position_rz_m": pos,
        "applied_n": f,
        "reaction_n": (k @ u.ravel() - f.ravel()).reshape(-1, 2),
        "fixed_dofs": fixed,
    }


def uniform_exact(c, nodes):
    if c.profile != 0:
        raise ValueError("uniform compression limit requires uniform traction")
    return np.column_stack(
        [
            c.poisson * c.pressure_pa / c.young_pa * nodes[:, 0],
            -c.pressure_pa / c.young_pa * nodes[:, 1],
        ]
    )


def audit(c, r):
    ops = operators(c)
    nodes, e, _, w, pos, k, f, fixed = ops
    for key, value in (
        ("nodes_rz_m", nodes),
        ("elements", e),
        ("gauss_weights_m3", w),
        ("gauss_position_rz_m", pos),
        ("applied_n", f),
        ("fixed_dofs", fixed),
    ):
        if not np.array_equal(r[key], value):
            raise ValueError("native meridian archive geometry/load mismatch")
    u = np.asarray(r["displacement_m"])
    if u.shape != nodes.shape or not np.isfinite(u).all():
        raise ValueError("invalid displacement")
    eps, s, sn = recovery(c, ops, u)
    for name, value in (("gauss_strain", eps), ("gauss_stress_pa", s), ("nodal_stress_pa", sn)):
        if not np.allclose(r[name], value, rtol=1e-10, atol=1e-10):
            raise ValueError("native constitutive replay mismatch")
    residual = k @ u.ravel() - f.ravel()
    if not np.allclose(r["reaction_n"], residual.reshape(-1, 2), rtol=1e-8, atol=1e-9):
        raise ValueError("native reaction replay mismatch")
    free = np.setdiff1d(np.arange(len(residual)), fixed)
    force = c.pressure_pa * np.pi * c.radius_m**2
    vol = np.pi * c.radius_m**2 * c.height_m
    elastic = 0.5 * np.sum(np.einsum("mgi,mgi->mg", eps, s) * w)
    mechanical = 0.5 * np.sum(f * u)
    # Dimensional axial support vs applied traction. A radial generalized
    # force is not a Cartesian resultant; only axial load is summed.
    reaction = np.zeros(len(residual))
    reaction[fixed] = residual[fixed]
    metrics = {
        "volume_relative": float(abs(w.sum() - vol) / vol),
        "applied_force_relative": float(abs(f[:, 1].sum() + force) / force),
        "axial_force_relative": float(abs((reaction[1::2] + f[:, 1]).sum()) / force),
        "free_weak_relative": float(np.linalg.norm(residual[free]) / force),
        "energy_relative": float(abs(elastic - mechanical) / max(abs(elastic), 1e-30)),
        "constraint_error_m": float(np.max(abs(u.ravel()[fixed]))),
        "top_mean_compression_m": float(-np.mean(u[nodes[:, 1] == c.height_m, 1])),
        "peak_nodal_stress_pa": float(np.max(np.abs(sn))),
        "elastic_energy_j": float(elastic),
    }
    if (
        max(
            metrics[key]
            for key in (
                "volume_relative",
                "applied_force_relative",
                "axial_force_relative",
                "free_weak_relative",
                "energy_relative",
                "constraint_error_m",
            )
        )
        > 1e-8
    ):
        raise ValueError("native coupon force/energy/regularity failed")
    if elastic <= 0 or metrics["top_mean_compression_m"] <= 0 or np.max(abs(eps)) > 0.02:
        raise ValueError("outside small-strain domain")
    if c.profile == 0:
        exact = uniform_exact(c, nodes)
        metrics["uniform_displacement_relative"] = float(
            np.linalg.norm(u - exact) / np.linalg.norm(exact)
        )
        est = np.array([0.0, -c.pressure_pa, 0.0, 0.0])
        metrics["uniform_stress_relative"] = float(
            np.linalg.norm(s - est) / (c.pressure_pa * np.sqrt(s.shape[0] * s.shape[1]))
        )
    return metrics
