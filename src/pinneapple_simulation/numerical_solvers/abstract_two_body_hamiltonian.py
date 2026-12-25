"""Pure dimensionless mathematical two-point-mass Hamiltonian exercise.

Closed isolated natural motion with total mass and coupling set to one,
zero barycenter, moderate bounded ellipse. No mapping to physical units,
equipment, navigation, propulsion, control, operational trajectory, or
optimization. Legacy dimensional astrophysics preset unchanged.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class AbstractTwoBodyConfig:
    scale: float = 1.0
    eccentricity: float = 0.2
    mass_fraction: float = 0.4
    angle: float = 0.1
    steps: int = 512

    def __post_init__(self):
        if not (
            0.75 <= self.scale <= 1.25
            and 0 <= self.eccentricity <= 0.45
            and 0.25 <= self.mass_fraction <= 0.5
            and -0.5 <= self.angle <= 0.5
            and isinstance(self.steps, int)
            and 32 <= self.steps <= 4096
        ):
            raise ValueError("Outside isolated abstract mathematical two-mass domain")

    @property
    def masses(self):
        return np.array([1 - self.mass_fraction, self.mass_fraction])

    @property
    def period(self):
        return 2 * np.pi * self.scale**1.5


def rotate(c, z):
    co, si = np.cos(c.angle), np.sin(c.angle)
    return np.asarray(z) @ np.array([[co, si], [-si, co]])


def initial(c):
    r = rotate(c, np.array([c.scale * (1 - c.eccentricity), 0.0]))
    v = rotate(c, np.array([0.0, np.sqrt((1 + c.eccentricity) / (c.scale * (1 - c.eccentricity)))]))
    m = c.masses
    return np.stack((-m[1] * r, m[0] * r)), np.stack((-m[1] * v, m[0] * v))


def acceleration(c, p):
    d = p[..., 1, :] - p[..., 0, :]
    r = np.linalg.norm(d, axis=-1)
    if np.any(r < 0.2):
        raise ValueError("Abstract bounded ellipse left noncollision domain")
    a = d / r[..., None] ** 3
    m = c.masses
    return np.stack((m[1] * a, -m[0] * a), axis=-2)


def solve(c):
    time = np.linspace(0, c.period, c.steps + 1)
    dt = c.period / c.steps
    p = np.empty((len(time), 2, 2))
    v = np.empty_like(p)
    p[0], v[0] = initial(c)
    for k in range(c.steps):
        a = acceleration(c, p[k])
        half = v[k] + dt * a / 2
        p[k + 1] = p[k] + dt * half
        v[k + 1] = half + dt * acceleration(c, p[k + 1]) / 2
    return dict(time=time, position=p, velocity=v, masses=c.masses)


def analytic(c, time):
    """Independent mathematical ellipse via bracketed scalar root."""
    M = np.asarray(time) / c.scale**1.5
    E = np.array(
        [
            brentq(lambda z, m=m: z - c.eccentricity * np.sin(z) - m, m - 1, m + 1, xtol=1e-14)
            for m in M
        ]
    )
    e = c.eccentricity
    a = c.scale
    r = rotate(c, a * np.column_stack((np.cos(E) - e, np.sqrt(1 - e * e) * np.sin(E))))
    v = rotate(
        c,
        np.column_stack((-np.sin(E), np.sqrt(1 - e * e) * np.cos(E)))
        / (np.sqrt(a) * (1 - e * np.cos(E))[:, None]),
    )
    m = c.masses
    return np.stack((-m[1] * r, m[0] * r), axis=1), np.stack((-m[1] * v, m[0] * v), axis=1)


def invariants(c, p, v):
    m = c.masses
    d = p[:, 1] - p[:, 0]
    r = np.linalg.norm(d, axis=1)
    if np.any(r < 1e-12) or not np.all(np.isfinite(r)):
        raise ValueError("Invalid coincident/nonfinite mathematical masses")
    E = 0.5 * np.sum(m[None, :, None] * v * v, axis=(1, 2)) - m.prod() / r
    H = np.sum(m[None, :] * (p[:, :, 0] * v[:, :, 1] - p[:, :, 1] * v[:, :, 0]), axis=1)
    P = np.sum(m[None, :, None] * v, axis=1)
    B = np.sum(m[None, :, None] * p, axis=1)
    return E, H, P, B, r


def audit(c, r):
    t = np.linspace(0, c.period, c.steps + 1)
    if not np.array_equal(r["time"], t) or not np.array_equal(r["masses"], c.masses):
        raise ValueError("Abstract time or mass evidence mismatch")
    p, v = r["position"], r["velocity"]
    if (
        p.shape != (len(t), 2, 2)
        or v.shape != p.shape
        or not np.all(np.isfinite(p))
        or not np.all(np.isfinite(v))
    ):
        raise ValueError("Invalid native mathematical states")
    p0, v0 = initial(c)
    dt = c.period / c.steps
    a = acceleration(c, p)
    rp = p[1:] - p[:-1] - dt * (v[:-1] + dt * a[:-1] / 2)
    rv = v[1:] - v[:-1] - dt * (a[:-1] + a[1:]) / 2
    E, H, P, B, dist = invariants(c, p, v)
    refp, refv = analytic(c, t)
    # Independent invariant constants from normalized analytic elements.
    e0 = -c.masses.prod() / (2 * c.scale)
    h0 = c.masses.prod() * np.sqrt(c.scale * (1 - c.eccentricity**2))
    return {
        "position_recurrence_max": float(np.max(abs(rp))),
        "velocity_recurrence_max": float(np.max(abs(rv))),
        "initial_max": float(max(np.max(abs(p[0] - p0)), np.max(abs(v[0] - v0)))),
        "energy_relative": float(np.max(abs(E - e0)) / abs(e0)),
        "angular_relative": float(np.max(abs(H - h0)) / abs(h0)),
        "linear_momentum_max": float(np.max(np.linalg.norm(P, axis=1))),
        "barycenter_max": float(np.max(np.linalg.norm(B, axis=1))),
        "position_relative_l2": float(np.linalg.norm(p - refp) / np.linalg.norm(refp)),
        "velocity_relative_l2": float(np.linalg.norm(v - refv) / np.linalg.norm(refv)),
        "minimum_separation": float(dist.min()),
        "cycle_position_return": float(np.linalg.norm(p[-1] - p0) / np.linalg.norm(p0)),
        "cycle_velocity_return": float(np.linalg.norm(v[-1] - v0) / np.linalg.norm(v0)),
    }
