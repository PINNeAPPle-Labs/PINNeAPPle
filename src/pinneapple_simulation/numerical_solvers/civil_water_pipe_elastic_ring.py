"""Separate civilian low-service-pressure water-plumbing elastic ring study.

Linear elastic illustrative plane-strain cross-section; restrained axial
strain; ordinary low water pressure only; no rating, failure, optimization,
high-pressure equipment, weapon or legacy operational mapping.
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class WaterRingConfig:
    radius_m: float = 0.05
    wall_m: float = 0.013
    modulus_pa: float = 2.5e9
    nu: float = 0.37
    pressure_pa: float = 180000.0
    n: int = 4

    def __post_init__(self):
        if (
            not np.isfinite(list(asdict(self).values())).all()
            or not 0.035 <= self.radius_m <= 0.07
            or not 0.009 <= self.wall_m <= 0.02
            or not 1.5e9 <= self.modulus_pa <= 4e9
            or not 0.3 <= self.nu <= 0.43
            or not 50000 <= self.pressure_pa <= 300000
            or not isinstance(self.n, int)
            or self.n < 2
        ):
            raise ValueError("Outside bounded illustrative civilian water-service scope")


def mesh(c):
    nt = 8 * c.n
    r = np.linspace(c.radius_m, c.radius_m + c.wall_m, c.n + 1)
    theta = np.arange(nt) * 2 * np.pi / nt
    rr, tt = np.meshgrid(r, theta, indexing="ij")
    nodes = np.column_stack([rr.ravel() * np.cos(tt.ravel()), rr.ravel() * np.sin(tt.ravel())])
    ids = np.arange(nodes.shape[0]).reshape(rr.shape)
    cells = np.stack(
        [ids[:-1], ids[1:], np.roll(ids[1:], -1, axis=1), np.roll(ids[:-1], -1, axis=1)], axis=-1
    ).reshape(-1, 4)
    # Zero exact tangential components at three cardinal points; remove
    # rigid translations and rotation without fixing radial motion.
    fixed = np.array([1, 2 * (nt // 4), 2 * (nt // 2) + 1])
    return nodes, cells, fixed


def system(c):
    nodes, cells, fixed = mesh(c)
    E, nu = c.modulus_pa, c.nu
    mu = E / (2 * (1 + nu))
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    D = np.array([[lam + 2 * mu, lam, 0], [lam, lam + 2 * mu, 0], [0, 0, mu]])
    coords = nodes[cells]
    dof = (2 * cells[:, :, None] + np.arange(2)).reshape(-1, 8)
    ks = np.zeros((len(cells), 8, 8))
    Bs = []
    weights = []
    gps = []
    for xi in (-1 / np.sqrt(3), 1 / np.sqrt(3)):
        for eta in (-1 / np.sqrt(3), 1 / np.sqrt(3)):
            N = 0.25 * np.array(
                [
                    (1 - xi) * (1 - eta),
                    (1 + xi) * (1 - eta),
                    (1 + xi) * (1 + eta),
                    (1 - xi) * (1 + eta),
                ]
            )
            grad = 0.25 * np.array(
                [
                    [-(1 - eta), -(1 - xi)],
                    [(1 - eta), -(1 + xi)],
                    [(1 + eta), (1 + xi)],
                    [-(1 + eta), (1 - xi)],
                ]
            )
            J = np.einsum("eia,ib->eab", coords, grad)
            det = np.linalg.det(J)
            if np.any(det <= 0):
                raise ValueError("Invalid civilian ring mesh")
            dx = np.einsum("ib,eba->eia", grad, np.linalg.inv(J))
            B = np.zeros((len(cells), 3, 8))
            B[:, 0, 0::2] = dx[:, :, 0]
            B[:, 1, 1::2] = dx[:, :, 1]
            B[:, 2, 0::2] = dx[:, :, 1]
            B[:, 2, 1::2] = dx[:, :, 0]
            ks += np.einsum("eai,ab,ebj,e->eij", B, D, B, det)
            Bs.append(B)
            weights.append(det)
            gps.append(np.einsum("i,eij->ej", N, coords))
    K = coo_matrix(
        (
            ks.ravel(),
            (
                np.broadcast_to(dof[:, :, None], ks.shape).ravel(),
                np.broadcast_to(dof[:, None, :], ks.shape).ravel(),
            ),
        ),
        shape=(2 * len(nodes), 2 * len(nodes)),
    ).tocsr()
    # Actual pressure traction on polygon inner face, unit axial depth.
    f = np.zeros((len(nodes), 2))
    nt = 8 * c.n
    a = np.arange(nt)
    b = np.roll(a, -1)
    edge = nodes[b] - nodes[a]
    face = c.pressure_pa * np.column_stack([edge[:, 1], -edge[:, 0]]) / 2
    np.add.at(f, a, face)
    np.add.at(f, b, face)
    return (
        nodes,
        cells,
        fixed,
        K,
        f.ravel(),
        dof,
        np.asarray(Bs),
        np.asarray(weights),
        np.asarray(gps),
        D,
    )


def analytic(c, points):
    r = np.linalg.norm(points, axis=-1)
    a = c.radius_m
    b = a + c.wall_m
    A = c.pressure_pa * a * a / (b * b - a * a)
    B = A * b * b
    u = (1 + c.nu) / c.modulus_pa * ((1 - 2 * c.nu) * A * r + B / r)
    return u[..., None] * points / r[..., None], A - B / r**2, A + B / r**2, 2 * c.nu * A


def fields(c, u, sys):
    nodes, cells, fixed, K, f, dof, Bs, weights, gps, D = sys
    strain = np.einsum("geij,ej->gei", Bs, u.ravel()[dof])
    stress = np.einsum("ij,gej->gei", D, strain)
    zstress = (
        c.modulus_pa * c.nu / ((1 + c.nu) * (1 - 2 * c.nu)) * (strain[..., 0] + strain[..., 1])
    )
    return strain, np.concatenate([stress, zstress[..., None]], axis=-1)


def solve(c):
    sys = system(c)
    nodes, cells, fixed, K, f, *_ = sys
    free = np.setdiff1d(np.arange(len(f)), fixed)
    u = np.zeros(len(f))
    u[free] = spsolve(K[free][:, free], f[free])
    strain, stress = fields(c, u.reshape(-1, 2), sys)
    return dict(
        nodes_m=nodes,
        cells=cells,
        fixed=fixed,
        load_n_per_m=f,
        displacement_m=u.reshape(-1, 2),
        gauss_points_m=sys[8],
        gauss_weight_m2=sys[7],
        strain=strain,
        stress_pa=stress,
    )


def diagnostics(c, u, *, sys=None):
    sys = system(c) if sys is None else sys
    nodes, cells, fixed, K, f, dof, Bs, w, gps, D = sys
    if u.shape != nodes.shape or not np.isfinite(u).all():
        raise ValueError("Complete civilian ring node field required")
    v = u.ravel()
    res = K @ v - f
    free = np.setdiff1d(np.arange(len(f)), fixed)
    scale = max(np.linalg.norm(f), 1e-12)
    ref, sr, st, sz = analytic(c, gps)
    del ref
    exact = analytic(c, nodes)[0]
    strain, stress = fields(c, u, sys)
    r = np.linalg.norm(gps, axis=-1)
    nx = gps[..., 0] / r
    ny = gps[..., 1] / r
    rr = stress[..., 0] * nx**2 + stress[..., 1] * ny**2 + 2 * stress[..., 2] * nx * ny
    tt = stress[..., 0] * ny**2 + stress[..., 1] * nx**2 - 2 * stress[..., 2] * nx * ny
    stress_error = np.sqrt(
        np.sum(w * ((rr - sr) ** 2 + (tt - st) ** 2 + (stress[..., 3] - sz) ** 2))
        / np.sum(w * (sr**2 + st**2 + sz**2))
    )
    energy_integral = float(np.sum(w * np.sum(stress[..., :3] * strain, axis=-1)))
    work = float(v @ f)
    forces = f.reshape(-1, 2)
    # Stress/strain energy integration, global planar resultant and moment.
    return dict(
        displacement_relative_l2=float(np.linalg.norm(u - exact) / np.linalg.norm(exact)),
        stress_relative_l2=float(stress_error),
        weak_balance_relative=float(np.linalg.norm(res[free]) / scale),
        constraint_relative=float(np.max(abs(v[fixed])) / np.max(abs(exact))),
        reaction_relative=float(np.linalg.norm(res[fixed]) / scale),
        net_force_relative=float(np.linalg.norm(forces.sum(axis=0)) / scale),
        moment_relative=float(
            abs(np.sum(nodes[:, 0] * forces[:, 1] - nodes[:, 1] * forces[:, 0]))
            / (scale * (c.radius_m + c.wall_m))
        ),
        energy_identity_relative=abs(energy_integral - work)
        / max(abs(energy_integral), abs(work), 1e-20),
        assembly_energy_relative=abs(float(v @ K @ v) - energy_integral)
        / max(abs(energy_integral), 1e-20),
        area_relative=abs(float(w.sum()) - np.pi * ((c.radius_m + c.wall_m) ** 2 - c.radius_m**2))
        / (np.pi * ((c.radius_m + c.wall_m) ** 2 - c.radius_m**2)),
        mean_inner_radial_displacement_m=float(
            np.mean(np.sum(u[: 8 * c.n] * nodes[: 8 * c.n], axis=1) / c.radius_m)
        ),
    )


def audit(c, r):
    sys = system(c)
    u = r["displacement_m"]
    strain, stress = fields(c, u, sys)
    for key, expected in (
        ("nodes_m", sys[0]),
        ("cells", sys[1]),
        ("fixed", sys[2]),
        ("load_n_per_m", sys[4]),
        ("gauss_points_m", sys[8]),
        ("gauss_weight_m2", sys[7]),
        ("strain", strain),
        ("stress_pa", stress),
    ):
        if not np.array_equal(r[key], expected):
            raise ValueError(f"Civilian ring archive mismatch: {key}")
    return diagnostics(c, u, sys=sys)
