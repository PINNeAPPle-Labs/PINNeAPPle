"""Pure mathematical scalar Laplace Dirichlet exercise in a bounded planar annulus.

No exterior domain, physical potential, motion, dynamics, forces or orbital
meaning. A log-polar coordinate transformation gives a flat periodic strip.
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class AnnulusConfig:
    inner: float = 0.8
    ratio: float = 2.0
    amplitude: float = 1.0
    outer_wave: float = 0.4
    offset: float = 0.2
    third: float = 0.15
    n: int = 16

    def __post_init__(self):
        if (
            not np.isfinite(list(asdict(self).values())).all()
            or self.inner <= 0
            or not 1.2 <= self.ratio <= 4
            or not isinstance(self.n, int)
            or self.n < 4
        ):
            raise ValueError("Invalid dimensionless annulus")


def axes(c):
    return np.linspace(0, np.log(c.ratio), c.n + 1), np.linspace(0, 2 * np.pi, 4 * c.n + 1)


def boundaries(c, theta):
    return c.amplitude * np.cos(2 * theta) + c.third * np.sin(
        3 * theta
    ), c.offset + c.outer_wave * np.sin(2 * theta)


def exact(c, s, theta):
    # Independent continuous separation of variables with prescribed data.
    L = np.log(c.ratio)
    return (
        c.amplitude * np.cos(2 * theta) * np.sinh(2 * (L - s)) / np.sinh(2 * L)
        + c.third * np.sin(3 * theta) * np.sinh(3 * (L - s)) / np.sinh(3 * L)
        + c.outer_wave * np.sin(2 * theta) * np.sinh(2 * s) / np.sinh(2 * L)
        + c.offset * s / L
    )


def fluxes(c, u):
    s, theta = axes(c)
    ds = s[1] - s[0]
    dt = theta[1] - theta[0]
    r0, r1 = boundaries(c, (theta[:-1] + theta[1:]) / 2)
    # Signed strip face flux; angular faces periodic exactly.
    fr = np.vstack(
        (2 * dt / ds * (r0 - u[0]), dt / ds * (u[:-1] - u[1:]), 2 * dt / ds * (u[-1] - r1))
    )
    fa = ds / dt * (u - np.roll(u, -1, axis=1))
    return fr, fa


def solve(c):
    s, theta = axes(c)
    ds = s[1] - s[0]
    dt = theta[1] - theta[0]
    ids = np.arange(c.n * 4 * c.n).reshape(c.n, 4 * c.n)
    i = np.r_[ids[:-1, :].ravel(), ids.ravel()]
    j = np.r_[ids[1:, :].ravel(), np.roll(ids, -1, axis=1).ravel()]
    g = np.r_[np.full(ids[:-1, :].size, dt / ds), np.full(ids.size, ds / dt)]
    d = np.zeros(ids.size)
    b = np.zeros(ids.size)
    r0, r1 = boundaries(c, (theta[:-1] + theta[1:]) / 2)
    d[ids[0]] = 2 * dt / ds
    d[ids[-1]] = 2 * dt / ds
    b[ids[0]] = 2 * dt / ds * r0
    b[ids[-1]] = 2 * dt / ds * r1
    A = coo_matrix(
        (np.r_[g, g, -g, -g, d], (np.r_[i, j, i, j, ids.ravel()], np.r_[i, j, j, i, ids.ravel()])),
        shape=(ids.size, ids.size),
    ).tocsr()
    u = spsolve(A, b).reshape(ids.shape)
    fr, fa = fluxes(c, u)
    return dict(s_edges=s, theta_edges=theta, scalar=u, radial_flux=fr, angular_flux=fa)


def diagnostics(c, u):
    s, theta = axes(c)
    ds = s[1] - s[0]
    dt = theta[1] - theta[0]
    if u.shape != (c.n, 4 * c.n) or not np.isfinite(u).all():
        raise ValueError("Invalid complete annular scalar grid")
    sc = (s[:-1] + s[1:]) / 2
    tc = (theta[:-1] + theta[1:]) / 2
    r0, r1 = boundaries(c, tc)
    fr, fa = fluxes(c, u)
    ref = exact(c, sc[:, None], tc[None, :])
    # Weighted physical planar dimensionless area, no physical units.
    w = 0.5 * c.inner**2 * np.diff(np.exp(2 * s))[:, None] * dt
    scale = max(1e-12, float(np.sum(abs(fr[0])) + np.sum(abs(fr[-1]))))
    local = np.diff(fr, axis=0) + fa - np.roll(fa, 1, axis=1)
    diss = float(
        np.sum(fr[1:-1] ** 2 * ds / dt)
        + np.sum(fr[[0, -1]] ** 2 * ds / (2 * dt))
        + np.sum(fa**2 * dt / ds)
    )
    work = float(np.dot(r0, fr[0]) - np.dot(r1, fr[-1]))
    expected = -2 * np.pi * c.offset / np.log(c.ratio)
    return dict(
        analytic_relative_l2=float(
            np.sqrt(np.sum(w * (u - ref) ** 2) / max(np.sum(w * ref**2), 1e-24))
        ),
        local_flux_relative=float(np.sum(abs(local)) / scale),
        global_flux_relative=abs(float(np.sum(fr[-1]) - np.sum(fr[0]))) / scale,
        mean_flux_relative=max(
            abs(float(fr[0].sum()) - expected), abs(float(fr[-1].sum()) - expected)
        )
        / scale,
        energy_identity_relative=abs(work - diss) / max(abs(work), diss, 1e-12),
        bounds_error=max(
            0.0,
            float(u.max()) - max(float(r0.max()), float(r1.max())),
            min(float(r0.min()), float(r1.min())) - float(u.min()),
        )
        / max(float(np.ptp(np.r_[r0, r1])), 1e-12),
    )


def audit(c, r):
    s, t = axes(c)
    if not np.array_equal(s, r["s_edges"]) or not np.array_equal(t, r["theta_edges"]):
        raise ValueError("Annular chart mismatch")
    u = r["scalar"]
    fr, fa = fluxes(c, u)
    if not np.array_equal(fr, r["radial_flux"]) or not np.array_equal(fa, r["angular_flux"]):
        raise ValueError("Annular face flux mismatch")
    return diagnostics(c, u)
