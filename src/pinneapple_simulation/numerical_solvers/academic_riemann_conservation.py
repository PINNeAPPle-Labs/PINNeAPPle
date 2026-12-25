"""Bounded dimensionless textbook mathematical Riemann conservation-law example.

Only the academic idealized one-dimensional initial-value profile; not an
apparatus, blast, detonation, propulsion, weapon, or high-pressure system.
"""

from dataclasses import asdict, dataclass

import numpy as np

from pinneapple_physics.pde_environment.presets.astrophysics import sod_exact_solution


@dataclass(frozen=True)
class RiemannConfig:
    length: float = 1.0
    split: float = 0.5
    right_density: float = 0.125
    right_pressure: float = 0.1
    gamma: float = 1.4
    end: float = 0.15
    n: int = 256
    cfl: float = 0.4

    def __post_init__(self):
        if (
            not np.isfinite(list(asdict(self).values())).all()
            or not 0.8 <= self.length <= 1.5
            or not 0.35 <= self.split <= 0.65
            or not 0.125 <= self.right_density <= 1
            or not 0.1 <= self.right_pressure <= 1
            or not 1.25 <= self.gamma <= 1.67
            or not 0.01 <= self.end <= 0.2
            or not isinstance(self.n, int)
            or self.n < 32
            or not 0 < self.cfl <= 0.45
        ):
            raise ValueError("Out of bounded mathematical test scope")
        # Conservative guard keeps the exercise before domain-end interactions.
        if self.end * 2.2 >= self.length * min(self.split, 1 - self.split):
            raise ValueError("Use pre-interaction mathematical time window")


def initial(c):
    x = np.linspace(0, c.length, c.n + 1)
    ul = np.array([1.0, 0.0, 1.0 / (c.gamma - 1)])
    ur = np.array([c.right_density, 0.0, c.right_pressure / (c.gamma - 1)])
    fraction = np.clip((c.split * c.length - x[:-1]) / np.diff(x), 0, 1)
    return x, fraction[:, None] * ul + (1 - fraction[:, None]) * ur, ul, ur


def primitive(c, u):
    rho = u[..., 0]
    if np.any(rho <= 0) or not np.isfinite(u).all():
        raise ValueError("Non-admissible mathematical density")
    v = u[..., 1] / rho
    p = (c.gamma - 1) * (u[..., 2] - 0.5 * rho * v * v)
    if np.any(p <= 0):
        raise ValueError("Non-admissible mathematical pressure")
    return rho, v, p


def physical_flux(c, u):
    rho, v, p = primitive(c, u)
    return np.stack([rho * v, rho * v * v + p, (u[..., 2] + p) * v], axis=-1), abs(v) + np.sqrt(
        c.gamma * p / rho
    )


def solve(c):
    x, u0, ul, ur = initial(c)
    u = u0.copy()
    dx = c.length / c.n
    t = 0.0
    history = [u.copy()]
    times = [0.0]
    boundary = []
    while t < c.end:
        padded = np.vstack([ul, u, ur])
        f, speed = physical_flux(c, padded)
        dt = min(c.cfl * dx / float(speed.max()), c.end - t)
        if dt <= 0:
            raise ValueError("Invalid time step")
        face = 0.5 * (f[:-1] + f[1:]) - 0.5 * np.maximum(speed[:-1], speed[1:])[:, None] * (
            padded[1:] - padded[:-1]
        )
        u = u - dt / dx * np.diff(face, axis=0)
        primitive(c, u)  # never clip, fail closed
        boundary.append(dt * (face[0] - face[-1]))
        t = min(c.end, t + dt)
        times.append(t)
        history.append(u.copy())
    return dict(
        edges=x,
        times=np.asarray(times),
        history=np.asarray(history),
        boundary_increment=np.asarray(boundary),
    )


def exact_average(c, t):
    x, _, _, _ = initial(c)
    # Independent legacy exact self-similar scalar profile, integrated at
    # cell quadrature nodes. No FV flux reuse.
    z, w = np.polynomial.legendre.leggauss(16)
    nodes = (x[:-1, None] + x[1:, None]) / 2 + np.diff(x)[:, None] * z / 2
    r = sod_exact_solution(
        nodes.ravel(),
        t,
        gamma=c.gamma,
        rho_l=1.0,
        p_l=1.0,
        rho_r=c.right_density,
        p_r=c.right_pressure,
        x0=c.length * c.split,
    )
    rho = r["rho"]
    v = r["u"]
    p = r["p"]
    a = np.column_stack([rho, rho * v, p / (c.gamma - 1) + 0.5 * rho * v * v]).reshape(c.n, -1, 3)
    return np.sum(a * w[None, :, None] / 2, axis=1)


def diagnostics(c, u, *, boundary=None):
    x, u0, ul, ur = initial(c)
    dx = c.length / c.n
    if u.shape != u0.shape or not np.isfinite(u).all():
        raise ValueError("Complete final mathematical cell field required")
    ref = exact_average(c, c.end)
    scale = np.array([1.0, 1.0, 1.0 / (c.gamma - 1)])
    rel = np.sum(abs((u - ref) / scale)) / max(np.sum(abs(ref / scale)), 1e-12)
    rho = u[:, 0]
    v = np.divide(u[:, 1], rho, out=np.zeros_like(rho), where=rho != 0)
    p = (c.gamma - 1) * (u[:, 2] - 0.5 * rho * v * v)
    expected = c.end * (physical_flux(c, ul)[0] - physical_flux(c, ur)[0])
    change = dx * (u - u0).sum(axis=0)
    div = scale * c.length
    return dict(
        exact_relative_l1=float(rel),
        mass_balance=float(
            abs(change[0] - (expected if boundary is None else boundary)[0]) / div[0]
        ),
        momentum_balance=float(
            abs(change[1] - (expected if boundary is None else boundary)[1]) / div[1]
        ),
        energy_balance=float(
            abs(change[2] - (expected if boundary is None else boundary)[2]) / div[2]
        ),
        prescribed_boundary_relative=float(np.max(abs((change - expected) / div))),
        positivity_violation=float(max(0.0, -rho.min(), -p.min())),
        nonpositive_fraction=float(np.mean((rho <= 0) | (p <= 0))),
        min_density=float(rho.min()),
        min_pressure=float(p.min()),
    )


def audit(c, r):
    x, u0, _, _ = initial(c)
    hist = r["history"]
    times = r["times"]
    bc = r["boundary_increment"]
    if (
        not np.array_equal(x, r["edges"])
        or not np.array_equal(hist[0], u0)
        or hist.shape != (len(times), c.n, 3)
        or bc.shape != (len(times) - 1, 3)
        or times[0] != 0
        or times[-1] != c.end
        or not np.all(np.diff(times) > 0)
    ):
        raise ValueError("Native mathematical history mismatch")
    primitive(c, hist)
    dx = c.length / c.n
    closure = np.max(abs(dx * np.diff(hist.sum(axis=1), axis=0) - bc))
    d = diagnostics(c, hist[-1], boundary=bc.sum(axis=0))
    d["step_balance"] = float(closure)
    d["steps"] = len(times) - 1
    return d
