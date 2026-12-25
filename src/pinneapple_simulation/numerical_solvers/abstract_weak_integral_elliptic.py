"""Pure dimensionless weak-integral elliptic mathematics exercise.

No physical conversion, Maxwell field, frequency, equipment or application.
P1 Galerkin on abstract rectangle, manufactured scalar mixed boundary.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

LIMITATIONS = (
    "Dimensionless abstract scalar elliptic weak-integral mathematics, not Maxwell, "
    "wave propagation, EM equipment, real sources, RF, accelerator or application. "
    "Existing legacy preset untouched and not validated by this exercise."
)


@dataclass(frozen=True)
class WeakIntegralConfig:
    length: float = 1.2
    width: float = 0.85
    amplitude: float = 0.8
    slope: float = 0.3
    variation: float = 0.2
    reaction: float = 0.7
    nx: int = 24
    ny: int = 20

    def validate(self):
        v = [self.length, self.width, self.amplitude, self.slope, self.variation, self.reaction]
        if (
            not np.all(np.isfinite(v))
            or min(self.length, self.width, self.amplitude) <= 0
            or self.reaction < 0
            or abs(self.slope) > 1
            or abs(self.variation) > 0.8
        ):
            raise ValueError("Outside abstract manufactured elliptic exercise")
        if any(not isinstance(n, int) or not 4 <= n <= 160 for n in (self.nx, self.ny)):
            raise ValueError("Unsupported abstract mesh")


def exact(c, p):
    x, y = np.moveaxis(np.asarray(p), -1, 0)
    a = np.pi / c.length
    b = np.pi / c.width
    f = 1 + c.slope * y / c.width + c.variation * np.cos(b * y)
    df = c.slope / c.width - c.variation * b * np.sin(b * y)
    u = c.amplitude * np.sin(a * x) * f
    grad = np.stack(
        (c.amplitude * a * np.cos(a * x) * f, c.amplitude * np.sin(a * x) * df), axis=-1
    )
    rhs = (a * a + c.reaction) * u + c.amplitude * np.sin(a * x) * c.variation * b * b * np.cos(
        b * y
    )
    return u, grad, rhs


def mesh(c):
    c.validate()
    x = np.linspace(0, c.length, c.nx + 1)
    y = np.linspace(0, c.width, c.ny + 1)
    X, Y = np.meshgrid(x, y, indexing="ij")
    pts = np.column_stack((X.ravel(), Y.ravel()))
    ids = np.arange(len(pts)).reshape(c.nx + 1, c.ny + 1)
    a = ids[:-1, :-1].ravel()
    b = ids[1:, :-1].ravel()
    d = ids[:-1, 1:].ravel()
    e = ids[1:, 1:].ravel()
    conn = np.vstack((np.column_stack((a, b, e)), np.column_stack((a, e, d))))
    fixed = np.r_[ids[0], ids[-1]]
    boundary = np.vstack(
        (np.column_stack((ids[:-1, 0], ids[1:, 0])), np.column_stack((ids[:-1, -1], ids[1:, -1])))
    )
    side = np.r_[-np.ones(c.nx), np.ones(c.nx)]
    return pts, conn, fixed, boundary, side


def element_geometry(p, t):
    xy = p[t]
    v1 = xy[:, 1] - xy[:, 0]
    v2 = xy[:, 2] - xy[:, 0]
    twice = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
    if np.min(twice) <= 0:
        raise ValueError("Nonpositive triangle")
    grad = np.stack((xy[:, 1] - xy[:, 2], xy[:, 2] - xy[:, 0], xy[:, 0] - xy[:, 1]), axis=1)
    grad = np.stack((grad[..., 1], -grad[..., 0]), axis=-1) / twice[:, None, None]
    return xy, twice / 2, grad


def assemble(c):
    p, t, fix, edges, side = mesh(c)
    xy, A, g = element_geometry(p, t)
    K = A[:, None, None] * np.einsum("tik,tjk->tij", g, g)
    M = A[:, None, None] * (np.ones((3, 3)) + np.eye(3))[None, :, :] / 12
    rows = np.repeat(t, 3, axis=1).ravel()
    cols = np.tile(t, (1, 3)).ravel()
    kn = coo_matrix((K.ravel(), (rows, cols)), shape=(len(p), len(p))).tocsr()
    mn = coo_matrix((M.ravel(), (rows, cols)), shape=(len(p), len(p))).tocsr()
    bary = np.array([[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])
    _, _, f = exact(c, np.einsum("qi,tik->tqk", bary, xy))
    local = A[:, None] * np.einsum("tq,qi->ti", f, bary) / 3
    load = np.zeros(len(p))
    np.add.at(load, t.ravel(), local.ravel())
    # Nonzero prescribed mathematical normal derivative on horizontal sides.
    G = np.array([0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3)])
    B = np.column_stack((1 - G, G))
    z = np.einsum("qi,eik->eqk", B, p[edges])
    _, du, _ = exact(c, z)
    q = du[..., 1] * side[:, None]
    length = np.linalg.norm(p[edges[:, 1]] - p[edges[:, 0]], axis=1)
    local = length[:, None] * np.einsum("eq,qi->ei", q, B) / 2
    natural = np.zeros(len(p))
    np.add.at(natural, edges.ravel(), local.ravel())
    return p, t, fix, edges, side, kn, mn, load, natural


def solve(c):
    p, t, fix, edges, side, K, M, load, natural = assemble(c)
    A = K + c.reaction * M
    rhs = load + natural
    free = np.setdiff1d(np.arange(len(p)), fix)
    u = np.zeros(len(p))
    u[free] = spsolve(A[free][:, free], rhs[free])
    reaction = A @ u - rhs
    return dict(
        points=p,
        triangles=t,
        dirichlet=fix,
        natural_edges=edges,
        normal_sign=side,
        scalar=u,
        volume_load=load,
        natural_load=natural,
        reaction=reaction,
    )


def audit(c, r):
    p, t, fix, edges, side, K, M, load, natural = assemble(c)
    for key, value in (
        ("points", p),
        ("triangles", t),
        ("dirichlet", fix),
        ("natural_edges", edges),
        ("normal_sign", side),
    ):
        if not np.array_equal(r[key], value):
            raise ValueError("Abstract mesh/BC archive mismatch")
    u = r["scalar"]
    if u.shape != (len(p),) or not np.all(np.isfinite(u)):
        raise ValueError("Invalid native scalar")
    A = K + c.reaction * M
    rhs = load + natural
    react = A @ u - rhs
    free = np.setdiff1d(np.arange(len(p)), fix)
    norm = max(np.linalg.norm(rhs), 1e-30)
    lhs = float(u @ A @ u)
    work = float(u @ rhs)
    reaction_total = float(np.sum(react[fix]))
    exact_flux = -2 * c.amplitude * np.pi * c.width / c.length * (1 + c.slope / 2)
    integral = float(np.sum(M @ u))
    xy, area, grad = element_geometry(p, t)
    # Independent higher-order Gauss quadrature via square-to-triangle map.
    a, w = np.polynomial.legendre.leggauss(5)
    a = (a + 1) / 2
    w = w / 2
    b, s = np.meshgrid(a, a, indexing="ij")
    ww = (w[:, None] * w[None, :] * (1 - b)).ravel() * 2
    bary = np.column_stack(
        ((1 - b).ravel() * (1 - s).ravel(), b.ravel(), (1 - b).ravel() * s.ravel())
    )
    z = np.einsum("qi,tik->tqk", bary, xy)
    exact_u, exact_g, _ = exact(c, z)
    interp = u[t] @ bary.T
    grad_u = np.einsum("ti,tik->tk", u[t], grad)
    mass_error = np.sum(area[:, None] * ww * (interp - exact_u) ** 2)
    mass_ref = np.sum(area[:, None] * ww * exact_u**2)
    grad_error = np.sum(
        area[:, None, None] * ww[None, :, None] * (grad_u[:, None, :] - exact_g) ** 2
    )
    grad_ref = np.sum(area[:, None, None] * ww[None, :, None] * exact_g**2)
    return {
        "weak_residual_relative": float(np.linalg.norm(react[free]) / norm),
        "dirichlet_relative": float(np.max(abs(u[fix])) / c.amplitude),
        "weak_energy_relative": abs(lhs - work) / max(abs(lhs), abs(work), 1e-30),
        "global_balance_relative": abs(
            c.reaction * integral - np.sum(load) - np.sum(natural) - reaction_total
        )
        / max(abs(exact_flux), 1e-30),
        "mesh_measure_relative": abs(float(np.sum(area)) - c.length * c.width)
        / (c.length * c.width),
        "volume_load_archive_relative": float(np.linalg.norm(r["volume_load"] - load) / norm),
        "natural_load_archive_relative": float(np.linalg.norm(r["natural_load"] - natural) / norm),
        "reaction_archive_relative": float(
            np.linalg.norm(r["reaction"] - react) / max(np.linalg.norm(react), 1e-30)
        ),
        "analytic_l2_relative": float(np.sqrt(mass_error / mass_ref)),
        "analytic_h1_seminorm_relative": float(np.sqrt(grad_error / grad_ref)),
        "analytic_net_dirichlet_flux_relative": abs(reaction_total - exact_flux) / abs(exact_flux),
        "weak_energy": lhs,
        "scalar_integral": integral,
        "dirichlet_reaction": reaction_total,
    }
