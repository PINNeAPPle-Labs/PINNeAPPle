"""Civil low-load stationary annular material coupon with rounded bore reliefs.

Axisymmetric smooth circumferential reliefs, not real helical threads, contact,
or a proprietary connector. Unpressurized axial laboratory tension only.
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from .civil_solid_compression import constitutive, recovery, shape

LIMITATIONS = "Generic ordinary civil unpressurized stationary annular connector coupon, rounded circumferential reliefs, linear static isotropic elasticity, flat axial support and low axial traction. No mating contact, helical threads, make-up, proprietary TC50 dimensions, pressure, failure, rating or qualification."


@dataclass(frozen=True)
class GroovedCouponConfig:
    radius_m: float = 0.025
    wall_m: float = 0.012
    height_m: float = 0.10
    relief_m: float = 0.0015
    young_pa: float = 65e9
    poisson: float = 0.3
    pressure_pa: float = 1e6
    nr: int = 8
    nz: int = 48

    def __post_init__(self):
        if not np.isfinite(list(asdict(self).values())).all() or not (
            0.02 <= self.radius_m <= 0.04
            and 0.008 <= self.wall_m <= 0.02
            and 0.08 <= self.height_m <= 0.15
            and 0 <= self.relief_m <= 0.0025
            and self.relief_m <= self.wall_m * 0.25
            and 20e9 <= self.young_pa <= 120e9
            and 0.15 <= self.poisson <= 0.4
            and 0 <= self.pressure_pa <= 2e6
            and isinstance(self.nr, int)
            and 2 <= self.nr <= 40
            and isinstance(self.nz, int)
            and 12 <= self.nz <= 240
            and self.nz % 12 == 0
        ):
            raise ValueError("Outside bounded unpressurized civil coupon")


def mesh(c):
    z = np.linspace(0, c.height_m, c.nz + 1)
    # Three broad raised-cosine reliefs in the central half; no helical or standard profile.
    a = (z / c.height_m - 0.25) * 2
    h = np.where((a >= 0) & (a <= 1), 0.5 * c.relief_m * (1 - np.cos(6 * np.pi * a)), 0.0)
    inner = c.radius_m + h
    r = inner[None, :] + np.linspace(0, 1, c.nr + 1)[:, None] * (
        c.radius_m + c.wall_m - inner[None, :]
    )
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
            f[[a, b], 1] += N * c.pressure_pa * 2 * np.pi * r * (rb - ra) / 2 * w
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
    force = c.pressure_pa * np.pi * ((c.radius_m + c.wall_m) ** 2 - c.radius_m**2)
    r = nodes[: c.nz + 1, 0]
    z = nodes[: c.nz + 1, 1]
    volume = np.pi * np.sum(
        ((c.radius_m + c.wall_m) ** 2 - (r[:-1] ** 2 + r[:-1] * r[1:] + r[1:] ** 2) / 3)
        * np.diff(z)
    )
    energy = 0.5 * np.sum(np.einsum("egi,egi->eg", eps, s) * w)
    work = 0.5 * np.sum(f * u)
    scale = max(force, 1.0)
    uscale = max(c.pressure_pa * c.height_m / c.young_pa, 1e-10)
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
        constitutive_relative=float(np.max(abs(sig - s)) / max(c.pressure_pa, 1.0)),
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
    if c.relief_m == 0:
        p = r["nodes_rz_m"]
        exact = np.column_stack(
            (
                -c.poisson * c.pressure_pa / c.young_pa * p[:, 0],
                c.pressure_pa / c.young_pa * p[:, 1],
            )
        )
        d["uniform_displacement_relative"] = float(
            np.linalg.norm(r["displacement_m"] - exact) / max(np.linalg.norm(exact), 1e-10)
        )
        d["uniform_stress_relative"] = float(
            np.max(abs(r["gauss_stress_pa"] - [0.0, c.pressure_pa, 0.0, 0.0]))
            / max(c.pressure_pa, 1.0)
        )
    return d
