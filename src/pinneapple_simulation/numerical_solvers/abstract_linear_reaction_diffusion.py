"""Pure mathematical benign scalar linear diffusion and first-order decay."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import splu


@dataclass(frozen=True)
class DecayConfig:
    length: float = 1.0
    height: float = 1.0
    D: float = 0.02
    decay: float = 0.3
    amplitude: float = 0.7
    harmonic: float = 0.12
    duration: float = 1.0
    nx: int = 24
    ny: int = 24
    steps: int = 96

    def __post_init__(self):
        if (
            not np.isfinite(
                [
                    self.length,
                    self.height,
                    self.D,
                    self.decay,
                    self.amplitude,
                    self.harmonic,
                    self.duration,
                ]
            ).all()
            or not (
                0.7 <= self.length <= 1.5
                and 0.7 <= self.height <= 1.5
                and 0.001 <= self.D <= 0.06
                and 0 <= self.decay <= 1.0
                and 0 <= self.amplitude <= 1
                and abs(self.harmonic) <= 0.2
                and 0.25 <= self.duration <= 1.5
            )
            or not all(isinstance(v, int) and 4 <= v <= 512 for v in (self.nx, self.ny, self.steps))
            or self.steps % 2
        ):
            raise ValueError("Invalid dimensionless scalar decay benchmark")
        dt = self.duration / self.steps
        # CN RHS nonnegative sufficient condition; no hidden negative clipping.
        if (
            dt
            * (
                self.D * ((self.nx / self.length) ** 2 + (self.ny / self.height) ** 2)
                + self.decay / 2
            )
            > 1
        ):
            raise ValueError("Outside declared positivity-preserving CN screen")


def coordinates(c):
    return np.meshgrid(
        np.linspace(0, c.length, c.nx + 1), np.linspace(0, c.height, c.ny + 1), indexing="xy"
    )


def exact(c, t, *, discrete=False):
    x, y = coordinates(c)
    hx = c.length / c.nx
    hy = c.height / c.ny
    rates = []
    for m in (1, 2):
        if discrete:
            rate = (
                4
                * c.D
                * (
                    np.sin(m * np.pi / (2 * c.nx)) ** 2 / hx**2
                    + np.sin(np.pi / (2 * c.ny)) ** 2 / hy**2
                )
                + c.decay
            )
        else:
            rate = c.D * ((m * np.pi / c.length) ** 2 + (np.pi / c.height) ** 2) + c.decay
        rates.append(rate)
    t = np.asarray(t)[:, None, None]
    v = (
        c.amplitude
        * (
            np.exp(-rates[0] * t) * np.sin(np.pi * x / c.length)
            + c.harmonic * np.exp(-rates[1] * t) * np.sin(2 * np.pi * x / c.length)
        )
        * np.sin(np.pi * y / c.height)
    )
    v[:, [0, -1], :] = 0
    v[:, :, [0, -1]] = 0
    return v


def solve(c):
    x, y = coordinates(c)
    hx = c.length / c.nx
    hy = c.height / c.ny
    mx, my = c.nx - 1, c.ny - 1
    ax = diags([np.ones(mx - 1), -2 * np.ones(mx), np.ones(mx - 1)], [-1, 0, 1]) / hx**2
    ay = diags([np.ones(my - 1), -2 * np.ones(my), np.ones(my - 1)], [-1, 0, 1]) / hy**2
    A = c.D * (kron(eye(my), ax) + kron(ay, eye(mx))) - c.decay * eye(mx * my)
    dt = c.duration / c.steps
    identity = eye(mx * my)
    L = splu((identity - dt / 2 * A).tocsc())
    R = (identity + dt / 2 * A).tocsr()
    t = np.linspace(0, c.duration, c.steps + 1)
    h = exact(c, [0])[0]
    history = [h.copy()]
    for _ in range(c.steps):
        h = np.zeros_like(h)
        h[1:-1, 1:-1] = L.solve(R @ history[-1][1:-1, 1:-1].ravel()).reshape(my, mx)
        history.append(h)
    return {"x": x, "y": y, "time": t, "scalar_history": np.asarray(history)}


def audit(c, r):
    x, y = coordinates(c)
    t = np.linspace(0, c.duration, c.steps + 1)
    h = r["scalar_history"]
    if (
        not np.array_equal(r["x"], x)
        or not np.array_equal(r["y"], y)
        or not np.array_equal(r["time"], t)
        or h.shape != (len(t), *x.shape)
        or not np.isfinite(h).all()
    ):
        raise ValueError("Invalid mathematical scalar history")
    if not np.array_equal(h[0], exact(c, [0])[0]):
        raise ValueError("Initial scalar mismatch")
    dx = c.length / c.nx
    dy = c.height / c.ny
    dt = c.duration / c.steps
    mass = h[:, 1:-1, 1:-1].sum(axis=(1, 2)) * dx * dy
    out = c.D * (
        dy / dx * (h[:, 1:-1, 1].sum(axis=1) + h[:, 1:-1, -2].sum(axis=1))
        + dx / dy * (h[:, 1, 1:-1].sum(axis=1) + h[:, -2, 1:-1].sum(axis=1))
    )
    sink = c.decay * mass
    co = np.r_[0, np.cumsum(dt / 2 * (out[:-1] + out[1:]))]
    cs = np.r_[0, np.cumsum(dt / 2 * (sink[:-1] + sink[1:]))]
    scale = max(float(mass[0]), 1e-12)
    mid = (h[:-1] + h[1:]) / 2
    lap = (mid[:, 1:-1, 2:] + mid[:, 1:-1, :-2] - 2 * mid[:, 1:-1, 1:-1]) / dx**2 + (
        mid[:, 2:, 1:-1] + mid[:, :-2, 1:-1] - 2 * mid[:, 1:-1, 1:-1]
    ) / dy**2
    local = (h[1:, 1:-1, 1:-1] - h[:-1, 1:-1, 1:-1]) / dt - c.D * lap + c.decay * mid[:, 1:-1, 1:-1]
    analytic = exact(c, t)
    semi = exact(c, t, discrete=True)
    return {
        "balance_relative": float(np.max(abs(mass + co + cs - mass[0])) / scale),
        "local_equation_relative": float(np.max(abs(local)) / max(c.amplitude, 1e-12)),
        "boundary_abs_error": float(
            max(np.max(abs(h[:, [0, -1], :])), np.max(abs(h[:, :, [0, -1]])))
        ),
        "negative_violation": max(0.0, float(-h.min())),
        "maximum_principle_violation": max(0.0, float(h.max() - h[0].max())),
        "mass_increase_relative": max(0.0, float(np.diff(mass).max() / scale)),
        "continuum_relative_l2": float(
            np.linalg.norm(h[-1] - analytic[-1]) / max(np.linalg.norm(analytic[-1]), 1e-12)
        ),
        "semidiscrete_relative_l2": float(
            np.linalg.norm(h[-1] - semi[-1]) / max(np.linalg.norm(semi[-1]), 1e-12)
        ),
        "spatial_mode_relative_l2": float(
            np.linalg.norm(semi[-1] - analytic[-1]) / max(np.linalg.norm(analytic[-1]), 1e-12)
        ),
        "initial_mass": float(mass[0]),
        "final_mass": float(mass[-1]),
        "outflow_integral": float(co[-1]),
        "sink_integral": float(cs[-1]),
    }


def targets(c, r):
    h = r["scalar_history"]
    return np.stack((h[c.steps // 2], h[-1]), axis=-1)
