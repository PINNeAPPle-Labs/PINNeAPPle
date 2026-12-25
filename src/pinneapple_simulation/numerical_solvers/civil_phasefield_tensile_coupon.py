"""Civil unnotched tensile coupon, 2D plane-strain AT2 diffuse degradation.

Small static prescribed strain, homogeneous synthetic material. No sharp crack
trajectory, failure load, fracture toughness calibration or structural certification.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class PhaseCouponConfig:
    length: float = 0.12
    height: float = 0.24
    E: float = 30e9
    nu: float = 0.2
    Gc: float = 500.0
    l0: float = 0.022
    strain: float = 0.0004
    nx: int = 10
    ny: int = 20
    steps: int = 6

    def __post_init__(self):
        if (
            not np.isfinite(
                [self.length, self.height, self.E, self.nu, self.Gc, self.l0, self.strain]
            ).all()
            or not (
                0.08 <= self.length <= 0.22
                and 0.16 <= self.height <= 0.4
                and 15e9 <= self.E <= 60e9
                and 0 <= self.nu <= 0.3
                and 300 <= self.Gc <= 1000
                and 0.015 <= self.l0 <= 0.04
                and 0 <= self.strain <= 0.0007
            )
            or not all(isinstance(v, int) and 2 <= v <= 100 for v in (self.nx, self.ny, self.steps))
        ):
            raise ValueError("Invalid civil laboratory material coupon")


def mesh(c):
    p = np.stack(
        np.meshgrid(
            np.linspace(0, c.length, c.nx + 1), np.linspace(0, c.height, c.ny + 1), indexing="ij"
        ),
        axis=-1,
    ).reshape(-1, 2)
    ids = np.arange(len(p)).reshape(c.nx + 1, c.ny + 1)
    a, b, d, e = (
        ids[:-1, :-1].ravel(),
        ids[1:, :-1].ravel(),
        ids[:-1, 1:].ravel(),
        ids[1:, 1:].ravel(),
    )
    t = np.vstack((np.column_stack((a, b, e)), np.column_stack((a, e, d))))
    return p, t, ids


def geometry_operators(c):
    p, t, ids = mesh(c)
    X = p[t]
    m = np.concatenate((np.ones((len(t), 3, 1)), X), axis=2)
    grad = np.linalg.inv(m)[:, 1:, :]
    area = np.linalg.det(m) / 2
    B = np.zeros((len(t), 3, 6))
    B[:, 0, 0::2] = grad[:, 0]
    B[:, 1, 1::2] = grad[:, 1]
    B[:, 2, 0::2] = grad[:, 1]
    B[:, 2, 1::2] = grad[:, 0]
    lam = c.E * c.nu / ((1 + c.nu) * (1 - 2 * c.nu))
    mu = c.E / (2 * (1 + c.nu))
    D = np.array([[lam + 2 * mu, lam, 0], [lam, lam + 2 * mu, 0], [0, 0, mu]])
    dofs = (2 * t[:, :, None] + np.arange(2)).reshape(len(t), 6)
    fixed = np.r_[2 * ids[:, 0], 2 * ids[:, 0] + 1, 2 * ids[:, -1] + 1]
    free = np.setdiff1d(np.arange(2 * len(p)), fixed)
    Me = area[:, None, None] * (np.eye(3) + np.ones((3, 3))) / 12
    Ke = area[:, None, None] * np.einsum("eai,eaj->eij", grad, grad)
    base = area[:, None, None] * np.einsum("eai,ab,ebj->eij", B, D, B)
    return p, t, ids, area, B, D, dofs, fixed, free, Me, Ke, base


def scatter(elems, mat, n):
    k = elems.shape[1]
    return coo_matrix(
        (mat.ravel(), (np.repeat(elems, k, axis=1).ravel(), np.tile(elems, (1, k)).ravel())),
        shape=(n, n),
    ).tocsr()


def stiffness(op, phi):
    p, t, ids, area, B, D, dofs, fixed, free, Me, Ke, base = op
    z = 1 - phi[t]
    g = (
        np.sum(z * z, axis=1) / 6
        + (z[:, 0] * z[:, 1] + z[:, 0] * z[:, 2] + z[:, 1] * z[:, 2]) / 6
        + 1e-8
    )
    return scatter(dofs, base * g[:, None, None], 2 * len(p)), g


def phase_system(c, op, H):
    p, t, ids, area, B, D, dofs, fixed, free, Me, Ke, base = op
    A = scatter(t, (c.Gc / c.l0 + 2 * H)[:, None, None] * Me + c.Gc * c.l0 * Ke, len(p))
    b = np.zeros(len(p))
    np.add.at(b, t.ravel(), np.repeat(2 * H * area / 3, 3))
    return A, b


def elastic(c, op, phi, load):
    p, t, ids, area, B, D, dofs, fixed, free, Me, Ke, base = op
    K, g = stiffness(op, phi)
    u = np.zeros(2 * len(p))
    u[2 * ids[:, -1] + 1] = load
    u[free] = spsolve(K[free][:, free], -K[free][:, fixed] @ u[fixed])
    eps = np.einsum("eij,ej->ei", B, u[dofs])
    psi = 0.5 * np.einsum("ei,ij,ej->e", eps, D, eps)
    return u, psi, K, g


def solve(c):
    op = geometry_operators(c)
    p, t, ids, area, B, D, dofs, fixed, free, Me, Ke, base = op
    phi = np.zeros(len(p))
    H = np.zeros(len(t))
    histories = [phi.copy()]
    hs = [H.copy()]
    us = [np.zeros(2 * len(p))]
    iters = []
    for load in np.linspace(0, c.strain * c.height, c.steps + 1)[1:]:
        old = phi.copy()
        oldH = H.copy()
        for _it in range(1000):
            u, psi, K, g = elastic(c, op, phi, load)
            H = np.maximum(oldH, psi)
            A, b = phase_system(c, op, H)
            new = spsolve(A, b)
            if np.max(abs(new - phi)) < 1e-10:
                phi = new
                break
            phi = new
        else:
            raise ValueError(f"Staggered phase field did not converge at load={load}, config={c}")
        if phi.min() < -1e-9 or phi.max() > 1 + 1e-9 or np.min(phi - old) < -1e-8:
            raise ValueError(
                f"Damage bounds or irreversible history failed at load={load}, config={c}, range={phi.min()},{phi.max()}, min_increment={np.min(phi - old)}"
            )
        u, psi, K, g = elastic(c, op, phi, load)
        H = np.maximum(oldH, psi)
        histories.append(phi.copy())
        hs.append(H.copy())
        us.append(u.copy())
        iters.append(_it + 1)
    return {
        "points": p,
        "triangles": t,
        "damage_history": np.array(histories),
        "driving_history": np.array(hs),
        "displacement_history": np.array(us).reshape(-1, len(p), 2),
        "iterations": np.array(iters),
    }


def field_diagnostics(c, u, phi, H, load, op=None):
    op = geometry_operators(c) if op is None else op
    p, t, ids, area, B, D, dofs, fixed, free, Me, Ke, base = op
    u = np.asarray(u).ravel()
    phi = np.asarray(phi)
    if (
        u.shape != (2 * len(p),)
        or phi.shape != (len(p),)
        or not np.isfinite(u).all()
        or not np.isfinite(phi).all()
    ):
        raise ValueError("Invalid complete coupon field")
    K, g = stiffness(op, phi)
    reaction = K @ u
    A, b = phase_system(c, op, H)
    eps = np.einsum("eij,ej->ei", B, u[dofs])
    psi = 0.5 * np.einsum("ei,ij,ej->e", eps, D, eps)
    elastic_energy = float(np.sum(area * g * psi))
    frac = float(
        0.5 * c.Gc * np.sum(np.einsum("ei,eij,ej->e", phi[t], Me / c.l0 + c.l0 * Ke, phi[t]))
    )
    constrained = np.zeros_like(u)
    constrained[2 * ids[:, -1] + 1] = load
    top = float(np.sum(reaction[2 * ids[:, -1] + 1]))
    force_scale = max(c.E * c.strain * c.length, 1.0)
    support = np.zeros_like(reaction)
    support[fixed] = reaction[fixed]
    return {
        "elastic_residual_relative": float(np.linalg.norm(reaction[free]) / force_scale),
        "force_relative": float(np.linalg.norm(support.reshape(-1, 2).sum(axis=0)) / force_scale),
        "boundary_relative": float(
            np.max(abs(u[fixed] - constrained[fixed])) / max(c.strain * c.height, 1e-12)
        ),
        "phase_residual_relative": float(
            np.linalg.norm(A @ phi - b) / max(np.linalg.norm(b), 1e-12)
        ),
        "elastic_energy_relative": abs(elastic_energy - 0.5 * float(u @ reaction))
        / max(elastic_energy, abs(0.5 * float(u @ reaction)), 1e-12),
        "elastic_energy_j_per_m": elastic_energy,
        "damage_energy_j_per_m": frac,
        "reaction_n_per_m": top,
        "damage_max": float(phi.max()),
        "damage_min": float(phi.min()),
        "damage_mean": float(np.sum(area * phi[t].mean(axis=1)) / (c.length * c.height)),
        "damage_bound_violation": max(0.0, float(-phi.min()), float(phi.max() - 1)),
        "history_lower_violation": max(0.0, float(np.max(psi - H))) / max(float(np.max(H)), 1.0),
    }


def audit(c, r):
    op = geometry_operators(c)
    p, t, *_ = op
    if not np.array_equal(p, r["points"]) or not np.array_equal(t, r["triangles"]):
        raise ValueError("Archived phase mesh mismatch")
    ph, H, u = [
        np.asarray(r[k]) for k in ("damage_history", "driving_history", "displacement_history")
    ]
    if (
        ph.shape != (c.steps + 1, len(p))
        or H.shape != (c.steps + 1, len(t))
        or u.shape != (c.steps + 1, len(p), 2)
        or not all(np.isfinite(v).all() for v in (ph, H, u))
    ):
        raise ValueError("Invalid archive history")
    if max(np.max(abs(v[0])) for v in (ph, H, u)) > 1e-14:
        raise ValueError("Nonzero initial history")
    ds = []
    for i in range(1, c.steps + 1):
        eps = np.einsum("eij,ej->ei", op[4], u[i].ravel()[op[6]])
        psi = 0.5 * np.einsum("ei,ij,ej->e", eps, op[5], eps)
        if not np.allclose(H[i], np.maximum(H[i - 1], psi), rtol=1e-7, atol=1e-7):
            raise ValueError("Driving history mismatch")
        ds.append(field_diagnostics(c, u[i], ph[i], H[i], c.strain * c.height * i / c.steps, op))
    d = ds[-1].copy()
    for key in (
        "elastic_residual_relative",
        "force_relative",
        "boundary_relative",
        "phase_residual_relative",
        "elastic_energy_relative",
        "damage_bound_violation",
        "history_lower_violation",
    ):
        d[key] = max(v[key] for v in ds)
    d["irreversibility_violation"] = max(0.0, float(-np.diff(ph, axis=0).min()))
    if c.nu == 0:
        H0 = 0.5 * c.E * c.strain**2
        exact = 2 * H0 / (c.Gc / c.l0 + 2 * H0)
        d["homogeneous_damage_abs_error"] = float(np.max(abs(ph[-1] - exact)))
        d["homogeneous_displacement_abs_error"] = float(
            np.max(abs(u[-1] - np.column_stack((np.zeros(len(p)), p[:, 1] * c.strain))))
        )
        d["homogeneous_reaction_relative"] = abs(
            d["reaction_n_per_m"] - c.length * c.E * c.strain * ((1 - exact) ** 2 + 1e-8)
        ) / max(c.length * c.E * c.strain, 1.0)
    return d
