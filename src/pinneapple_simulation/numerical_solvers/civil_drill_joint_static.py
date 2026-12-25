"""Independent ordinary civilian drilling-component static axial elastic benchmark.

Unthreaded hollow tapered profile; no rotation, contact, pressure, well dynamics,
weapon, load-to-failure, rating or optimization.
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from .civil_solid_compression import constitutive, recovery, shape

LIMITATIONS = "Ordinary civilian oil/water well laboratory component; unthreaded hollow piecewise-linear tapered upset at both ends, static low-load axial tension, axisymmetric small-strain elasticity, bottom axial support and radial-free symmetry. No thread/contact, pressure, drilling dynamics, torsion, fracture, rating or optimization."


@dataclass(frozen=True)
class CivilDrillJointConfig:
    length_m: float = 0.54
    inner_radius_m: float = 0.038
    outer_radius_m: float = 0.060
    upset_ratio: float = 1.30
    young_modulus_pa: float = 205e9
    poisson_ratio: float = 0.29
    axial_force_n: float = 40000.0
    nr: int = 10
    axial_subdiv: int = 6

    def __post_init__(self):
        if not np.isfinite(list(asdict(self).values())).all() or not (
            0.40 <= self.length_m <= 0.70
            and 0.032 <= self.inner_radius_m <= 0.045
            and 0.052 <= self.outer_radius_m <= 0.07
            and 1.0 <= self.upset_ratio <= 1.45
            and 185e9 <= self.young_modulus_pa <= 220e9
            and 0.24 <= self.poisson_ratio <= 0.34
            and 0 <= self.axial_force_n <= 60000
            and isinstance(self.nr, int)
            and 2 <= self.nr <= 40
            and isinstance(self.axial_subdiv, int)
            and 2 <= self.axial_subdiv <= 24
        ):
            raise ValueError("Outside bounded ordinary civil unpressurized static component")

    @property
    def nz(self):
        return 9 * self.axial_subdiv

    @property
    def young_pa(self):
        return self.young_modulus_pa

    @property
    def poisson(self):
        return self.poisson_ratio

    @property
    def height_m(self):
        return self.length_m

    @property
    def traction_pa(self):
        return self.axial_force_n / (
            np.pi * ((self.outer_radius_m * self.upset_ratio) ** 2 - self.inner_radius_m**2)
        )


def profile(c):
    levels = np.array([0, 0.08, 0.16, 0.24, 0.40, 0.60, 0.76, 0.84, 0.92, 1.0]) * c.length_m
    outer = c.outer_radius_m * np.array(
        [c.upset_ratio, c.upset_ratio, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, c.upset_ratio, c.upset_ratio]
    )
    z = np.concatenate(
        [
            np.linspace(a, b, c.axial_subdiv, endpoint=False)
            for a, b in zip(levels[:-1], levels[1:], strict=True)
        ]
        + [levels[-1:]]
    )
    ro = np.interp(z, levels, outer)
    return z, ro


def mesh(c):
    z, ro = profile(c)
    r = c.inner_radius_m + np.linspace(0, 1, c.nr + 1)[:, None] * (ro[None, :] - c.inner_radius_m)
    nodes = np.column_stack((r.ravel(), np.broadcast_to(z, r.shape).ravel()))
    ids = np.arange(len(nodes)).reshape(r.shape)
    cells = np.column_stack(
        (ids[:-1, :-1].ravel(), ids[1:, :-1].ravel(), ids[1:, 1:].ravel(), ids[:-1, 1:].ravel())
    )
    return nodes, cells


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
            f[[a, b], 1] += N * c.traction_pa * 2 * np.pi * r * (rb - ra) / 2 * w
    fixed = np.unique(2 * np.flatnonzero(nodes[:, 1] == 0) + 1)
    return nodes, e, bmat, weights, positions, k, f, fixed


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


def diagnostics(c, u):
    ops = operators(c)
    nodes, e, b, w, pos, k, f, fixed = ops
    u = np.asarray(u)
    if u.shape != nodes.shape or not np.isfinite(u).all():
        raise ValueError("Complete finite displacement required")
    eps, s, sn = recovery(c, ops, u)
    residual = k @ u.ravel() - f.ravel()
    free = np.setdiff1d(np.arange(len(residual)), fixed)
    reaction = np.zeros_like(residual)
    reaction[fixed] = residual[fixed]
    force = c.axial_force_n
    r = nodes[-(c.nz + 1) :, 0]
    z = nodes[-(c.nz + 1) :, 1]
    volume = np.pi * np.sum(
        ((r[:-1] ** 2 + r[:-1] * r[1:] + r[1:] ** 2) / 3 - c.inner_radius_m**2) * np.diff(z)
    )
    energy = 0.5 * np.sum(np.einsum("egi,egi->eg", eps, s) * w)
    work = 0.5 * np.sum(f * u)
    scale = max(force, 1.0)
    uscale = max(c.traction_pa * c.height_m / c.young_pa, 1e-10)
    # Independent full 3D Lamé tensor and compliance trace reconstruction.
    lam = c.young_pa * c.poisson / ((1 + c.poisson) * (1 - 2 * c.poisson))
    mu = c.young_pa / (2 * (1 + c.poisson))
    sig = np.concatenate(
        (
            2 * mu * eps[:, :, :3] + lam * eps[:, :, :3].sum(axis=2, keepdims=True),
            mu * eps[:, :, 3:],
        ),
        axis=2,
    )
    return dict(
        volume_relative=float(abs(w.sum() - volume) / volume),
        applied_force_relative=float(abs(f[:, 1].sum() - force) / scale),
        axial_force_relative=float(abs((reaction[1::2] + f[:, 1]).sum()) / scale),
        free_weak_relative=float(np.linalg.norm(residual[free]) / scale),
        energy_relative=float(abs(energy - work) / max(abs(energy), abs(work), 1e-15)),
        constraint_relative=float(np.max(abs(u.ravel()[fixed])) / uscale),
        constitutive_relative=float(np.max(abs(sig - s)) / max(c.traction_pa, 1.0)),
        volume_m3=float(volume),
        applied_force_n=float(force),
        elastic_energy_j=float(energy),
        top_mean_displacement_m=float(np.mean(u[nodes[:, 1] == c.height_m, 1])),
        peak_gauss_stress_pa=float(np.max(abs(s))),
        max_strain=float(np.max(abs(eps))),
    )


def audit(c, r):
    fresh = solve(c)
    for k, v in fresh.items():
        if (
            k not in r
            or np.shape(r[k]) != np.shape(v)
            or not np.allclose(r[k], v, rtol=1e-9, atol=1e-10)
        ):
            raise ValueError(f"Archived {k} mismatch")
    d = diagnostics(c, r["displacement_m"])
    if c.upset_ratio == 1:
        p = r["nodes_rz_m"]
        exact = np.column_stack(
            (
                -c.poisson * c.traction_pa / c.young_pa * p[:, 0],
                c.traction_pa / c.young_pa * p[:, 1],
            )
        )
        d["uniform_displacement_relative"] = float(
            np.linalg.norm(r["displacement_m"] - exact) / max(np.linalg.norm(exact), 1e-10)
        )
        d["uniform_stress_relative"] = float(
            np.max(abs(r["gauss_stress_pa"] - [0.0, c.traction_pa, 0.0, 0.0]))
            / max(c.traction_pa, 1.0)
        )
    return d
