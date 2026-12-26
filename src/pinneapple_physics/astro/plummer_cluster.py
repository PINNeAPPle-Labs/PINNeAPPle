"""Collisionless Plummer stellar cluster in an analytic equilibrium mean field.

Dimensionless coordinates: G=M=a=1, velocity sqrt(GM/a), time sqrt(a**3/GM).
Equal-weight tracers evolve in the static smooth potential, not a direct N-body
simulation. No two-body encounters, mass segregation or stellar evolution.
"""
from dataclasses import dataclass

import numpy as np


def _radius(r):
    r = np.asarray(r, dtype=float)
    if not np.all(np.isfinite(r)) or np.any(r < 0):
        raise ValueError("radii must be finite and non-negative")
    return r


def enclosed_mass(r):
    """Analytic fraction of mass inside a 3-D radius (Plummer distribution)."""
    r = _radius(r)
    return (r / np.hypot(r, 1.0)) ** 3


def density(r):
    """Analytic spatial density in units M/a**3."""
    r = _radius(r)
    return 3.0 / (4.0 * np.pi) / np.hypot(r, 1.0) ** 5


def projected_mass(r):
    """Projected enclosed mass fraction, in an infinite line-of-sight cylinder."""
    r = _radius(r)
    return (r / np.hypot(r, 1.0)) ** 2


def projected_density(r):
    """Surface mass density in units M/a**2."""
    r = _radius(r)
    return 1.0 / np.pi / np.hypot(r, 1.0) ** 4


def projected_dispersion(r):
    """Analytic one-component line-of-sight velocity dispersion."""
    r = _radius(r)
    return np.sqrt(3 * np.pi / 64 / np.hypot(r, 1.0))


def _vectors(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 3 or not len(x) or not np.all(np.isfinite(x)):
        raise ValueError("expected a nonempty finite N-by-3 array")
    return x


def potential(x):
    """Specific gravitational potential, in GM/a."""
    x = _vectors(x)
    return -(1 + np.einsum("ij,ij->i", x, x)) ** -0.5


def acceleration(x):
    """Gradient of the smooth self-consistent Plummer potential."""
    x = _vectors(x)
    return -(1 + np.einsum("ij,ij->i", x, x))[:, None] ** -1.5 * x


def specific_energy(x, v):
    x, v = _vectors(x), _vectors(v)
    if x.shape != v.shape:
        raise ValueError("position and velocity shapes differ")
    return 0.5 * np.einsum("ij,ij->i", v, v) + potential(x)


def _isotropic(n, rng):
    cos_theta = rng.uniform(-1, 1, n)
    sin_theta = np.sqrt(1 - cos_theta**2)
    phi = rng.uniform(0, 2 * np.pi, n)
    return np.column_stack((sin_theta * np.cos(phi), sin_theta * np.sin(phi), cos_theta))


def sample_equilibrium(n, seed=0):
    """Sample full untruncated isotropic equilibrium; outputs (x, v).

    Invert the enclosed-mass CDF. Conditional squared speed in escape-speed
    units follows Beta(3/2, 9/2), derived from f(E) proportional to (-E)**(7/2)
    and isotropic velocity phase volume.
    """
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer")
    rng = np.random.default_rng(seed)
    u = np.maximum(rng.random(n), np.finfo(float).tiny)
    radius = 1 / np.sqrt(np.expm1(-2 / 3 * np.log(u)))
    x = radius[:, None] * _isotropic(n, rng)
    vesc = np.sqrt(-2 * potential(x))
    speed = vesc * np.sqrt(rng.beta(1.5, 4.5, n))
    v = speed[:, None] * _isotropic(n, rng)
    return x, v


@dataclass(frozen=True)
class ClusterEvolution:
    time: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    max_relative_energy_error: float
    max_absolute_angular_momentum_error: float


def evolve(x, v, duration, steps, snapshots=1):
    """Velocity Verlet, returning initial plus regularly spaced snapshots.

    Energy and angular momentum diagnostics include every integration step,
    not only saved snapshots. All distances/velocities/times are dimensionless.
    """
    x, v = _vectors(x).copy(), _vectors(v).copy()
    if x.shape != v.shape:
        raise ValueError("position and velocity shapes differ")
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be finite and positive")
    if not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if not isinstance(snapshots, (int, np.integer)) or snapshots < 1 or steps % snapshots:
        raise ValueError("snapshots must divide steps exactly")
    dt = duration / steps
    e0 = specific_energy(x, v)
    l0 = np.cross(x, v)
    # Denominator avoids ill-posed relative error for exactly zero-energy input.
    scale = np.maximum(np.abs(e0), 1e-12)
    e_err = l_err = 0.0
    xs, vs = [x.copy()], [v.copy()]
    a = acceleration(x)
    for step in range(1, steps + 1):
        v += 0.5 * dt * a
        x += dt * v
        a = acceleration(x)
        v += 0.5 * dt * a
        e_err = max(e_err, float(np.max(np.abs(specific_energy(x, v) - e0) / scale)))
        l_err = max(l_err, float(np.max(np.linalg.norm(np.cross(x, v) - l0, axis=1))))
        if step % (steps // snapshots) == 0:
            xs.append(x.copy())
            vs.append(v.copy())
    return ClusterEvolution(np.linspace(0, duration, snapshots + 1), np.asarray(xs),
                            np.asarray(vs), e_err, l_err)


def virial_ratio(x, v):
    """2K/(-W) estimator; W is sum(x dot acceleration), in the smooth field."""
    x, v = _vectors(x), _vectors(v)
    if x.shape != v.shape:
        raise ValueError("position and velocity shapes differ")
    w = -np.sum(x * acceleration(x))
    if w <= 0:
        raise ValueError("virial ratio undefined for zero virial term")
    return float(np.sum(v * v) / w)
