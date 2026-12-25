"""Static low-voltage classroom two-layer scalar dielectric weak reference.

The normalized rectangular coordinates and relative permittivity do not specify
an engineered device. Only 0 < V <= 1 V, prescribed analytic Dirichlet sides,
linear isotropic lossless layers. No breakdown, storage rating or optimization.
The manufactured source is a separate mathematical convergence control.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class DielectricConfig:
    width: float = 1.0
    interface: float = 0.48
    eps1: float = 1.7
    eps2: float = 3.8
    voltage: float = 0.7
    nx: int = 24
    ny: int = 12
    manufactured: float = 0.0

    def __post_init__(self):
        if not (
            0.7 <= self.width <= 1.3
            and 0.25 <= self.interface <= 0.75
            and 1 <= self.eps1 <= 5
            and 1 <= self.eps2 <= 5
            and 0.1 <= self.voltage <= 1
            and 0 <= self.manufactured <= 0.1
        ):
            raise ValueError("Outside classroom reference domain")
        if not (4 <= self.nx <= 128 and 2 <= self.ny <= 64):
            raise ValueError("Unsupported classroom grid")


def exact(c, points):
    x, y = np.asarray(points).T
    low = y <= c.interface
    slope = c.voltage / (c.interface / c.eps1 + (1 - c.interface) / c.eps2)
    ep = np.where(low, c.eps1, c.eps2)
    bottom = np.where(low, 0.0, c.interface)
    length = np.where(low, c.interface, 1 - c.interface)
    phase = np.pi * (y - bottom) / length
    k = np.pi / c.width
    f = np.sin(phase) ** 2
    gx = c.manufactured * k * np.cos(k * x) * f
    gy = slope / ep + c.manufactured * np.sin(k * x) * np.pi / length * np.sin(2 * phase)
    u = slope * (np.minimum(y, c.interface) / c.eps1 + np.maximum(y - c.interface, 0) / c.eps2)
    u += c.manufactured * np.sin(k * x) * f
    source = (
        c.manufactured
        * ep
        * np.sin(k * x)
        * (k * k * f - 2 * (np.pi / length) ** 2 * np.cos(2 * phase))
    )
    return u, np.stack((gx, gy), axis=1), source


def assemble(c):
    x = np.linspace(0, c.width, c.nx + 1)
    y = np.r_[np.linspace(0, c.interface, c.ny + 1), np.linspace(c.interface, 1, c.ny + 1)[1:]]
    xx, yy = np.meshgrid(x, y, indexing="ij")
    p = np.column_stack((xx.ravel(), yy.ravel()))
    grid = np.arange(len(p)).reshape(xx.shape)
    a, b, d, e = grid[:-1, :-1], grid[1:, :-1], grid[:-1, 1:], grid[1:, 1:]
    tri = np.concatenate(
        (np.stack((a, b, e), -1).reshape(-1, 3), np.stack((a, e, d), -1).reshape(-1, 3))
    )
    v = p[tri]
    m = np.concatenate((np.ones((*v.shape[:2], 1)), v), axis=-1)
    area = np.linalg.det(m) / 2
    grad = np.linalg.inv(m)[:, 1:, :].transpose(0, 2, 1)
    eps = np.where(v[:, :, 1].mean(axis=1) < c.interface, c.eps1, c.eps2)
    ke = eps[:, None, None] * area[:, None, None] * (grad @ grad.transpose(0, 2, 1))
    K = coo_matrix(
        (ke.ravel(), (np.repeat(tri, 3, axis=1).ravel(), np.tile(tri, (1, 3)).ravel())),
        shape=(len(p), len(p)),
    ).tocsr()
    # Positive tensor-product Gauss quadrature on the reference triangle.
    z, w = np.polynomial.legendre.leggauss(5)
    z, w = (z + 1) / 2, w / 2
    r, s = np.meshgrid(z, z, indexing="ij")
    wq = (2 * w[:, None] * w[None, :] * (1 - r)).ravel()
    bary = np.stack((1 - r - (1 - r) * s, r, (1 - r) * s), axis=-1).reshape(-1, 3)
    qp = np.einsum("qi,eij->eqj", bary, v)
    _, _, forcing = exact(c, qp.reshape(-1, 2))
    fe = area[:, None] * np.einsum("q,eq,qi->ei", wq, forcing.reshape(len(tri), -1), bary)
    f = np.bincount(tri.ravel(), weights=fe.ravel(), minlength=len(p))
    boundary = np.flatnonzero(
        (p[:, 0] == 0) | (p[:, 0] == c.width) | (p[:, 1] == 0) | (p[:, 1] == 1)
    )
    return p, tri, eps, area, grad, K, f, boundary


def solve(c):
    p, tri, eps, area, grad, K, f, fix = assemble(c)
    u = exact(c, p)[0]
    free = np.setdiff1d(np.arange(len(p)), fix)
    u[free] = spsolve(K[free][:, free], f[free] - K[free][:, fix] @ u[fix])
    reaction = K @ u - f
    g = np.einsum("eij,ei->ej", grad, u[tri])
    return dict(
        points=p,
        triangles=tri,
        eps=eps,
        area=area,
        phi=u,
        gradient=g,
        load=f,
        reaction=reaction,
        boundary=fix,
    )


def audit(c, result):
    p, tri, eps, area, grad, K, f, fix = assemble(c)
    for key, val in (
        ("points", p),
        ("triangles", tri),
        ("eps", eps),
        ("area", area),
        ("load", f),
        ("boundary", fix),
    ):
        if not np.array_equal(result[key], val):
            raise ValueError(f"Archived {key} differs from reconstructed mesh/load")
    u = np.asarray(result["phi"])
    if u.shape != (len(p),) or not np.all(np.isfinite(u)):
        raise ValueError("Invalid scalar field")
    react = K @ u - f
    g = np.einsum("eij,ei->ej", grad, u[tri])
    if not np.array_equal(result["reaction"], react) or not np.array_equal(result["gradient"], g):
        raise ValueError("Archived gradient or reaction inconsistent")
    free = np.setdiff1d(np.arange(len(p)), fix)
    ref = exact(c, p)[0]
    slope = c.voltage / (c.interface / c.eps1 + (1 - c.interface) / c.eps2)
    energy = float(np.sum(area * eps * np.sum(g * g, axis=1)) / 2)
    work = float((u @ f + u[fix] @ react[fix]) / 2)
    scale = max(c.voltage, slope, float(np.linalg.norm(f)), 1e-30)
    # Independent centroid-free continuous quadrature for L2 and gradient error.
    z, w = np.polynomial.legendre.leggauss(7)
    z, w = (z + 1) / 2, w / 2
    a, b = np.meshgrid(z, z, indexing="ij")
    q = np.stack((1 - a - (1 - a) * b, a, (1 - a) * b), axis=-1).reshape(-1, 3)
    qw = (2 * w[:, None] * w[None, :] * (1 - a)).ravel()
    qp = np.einsum("qi,eij->eqj", q, p[tri])
    ue, ge, _ = exact(c, qp.reshape(-1, 2))
    ue = ue.reshape(len(tri), -1)
    ge = ge.reshape(len(tri), -1, 2)
    actual = u[tri] @ q.T
    wt = area[:, None] * qw[None, :]
    l2 = float(np.sqrt(np.sum(wt * (actual - ue) ** 2) / np.sum(wt * ue**2)))
    h1 = float(
        np.sqrt(
            np.sum(wt * eps[:, None] * np.sum((g[:, None, :] - ge) ** 2, axis=-1))
            / np.sum(wt * eps[:, None] * np.sum(ge**2, axis=-1))
        )
    )
    out = dict(
        weak_relative=float(np.linalg.norm(react[free]) / scale),
        boundary_relative=float(np.max(abs(u[fix] - ref[fix])) / c.voltage),
        global_balance=float(abs(react.sum() + f.sum()) / scale),
        energy_relative=abs(energy - work) / max(energy, abs(work), 1e-30),
        mesh_area_relative=float(abs(area.sum() - c.width) / c.width),
        energy_normalized=energy,
        continuous_l2=l2,
        continuous_h1=h1,
    )
    if not c.manufactured:
        out.update(
            normal_flux_relative=float(np.max(abs(eps * g[:, 1] - slope)) / slope),
            lateral_flux_relative=float(np.max(abs(eps * g[:, 0])) / slope),
            analytic_energy_relative=abs(energy - c.width * slope * c.voltage / 2)
            / (c.width * slope * c.voltage / 2),
        )
    return out
