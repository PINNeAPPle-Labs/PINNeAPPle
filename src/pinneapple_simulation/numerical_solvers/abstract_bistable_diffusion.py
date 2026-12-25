"""Abstract dimensionless Allen–Cahn reaction–diffusion benchmark.

Scalar math only: no population data, influence, opinion or political
interpretation. Same polynomial PDE and homogeneous Neumann type as the
legacy preset, but compatible cosine initial data. Reaction changes the
integral of u, so verify source balance, not zero mass change.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BistableConfig:
    Lx: float = 1.0
    Ly: float = 1.0
    D: float = 0.012
    alpha: float = 0.6
    bias: float = 0.08
    amplitude: float = 0.35
    duration: float = 0.6
    n: int = 24
    steps: int = 160

    def __post_init__(self):
        if not (
            0.8 <= self.Lx <= 1.2
            and 0.8 <= self.Ly <= 1.2
            and 0.004 <= self.D <= 0.025
            and 0 <= self.alpha <= 1.2
            and -0.3 <= self.bias <= 0.3
            and 0 <= self.amplitude <= 0.6
            and abs(self.bias) + self.amplitude <= 0.9
            and 0.2 <= self.duration <= 1.0
            and isinstance(self.n, int)
            and 8 <= self.n <= 96
            and isinstance(self.steps, int)
            and 20 <= self.steps <= 2400
            and self.steps % 2 == 0
        ):
            raise ValueError("Outside declared abstract scalar benchmark")
        # SSPRK2 convex combination of monotone forward Euler updates.
        if (
            self.dt
            * (2 * self.D * ((self.n / self.Lx) ** 2 + (self.n / self.Ly) ** 2) + 2 * self.alpha)
            > 0.9
        ):
            raise ValueError("Explicit boundedness/CFL guard violated")

    @property
    def dt(self):
        return self.duration / self.steps


def axes(c):
    return (np.linspace(0, c.Lx, c.n + 1), np.linspace(0, c.Ly, c.n + 1))


def initial(c):
    x, y = axes(c)
    xx = (x[:-1] + x[1:]) / 2
    yy = (y[:-1] + y[1:]) / 2
    return c.bias + c.amplitude * np.cos(np.pi * xx[:, None] / c.Lx) * np.cos(
        np.pi * yy[None, :] / c.Ly
    )


def flux(c, u):
    # Face-normal diffusive flux positive in +coordinate direction.
    fx = np.zeros((c.n + 1, c.n))
    fy = np.zeros((c.n, c.n + 1))
    fx[1:-1] = -c.D * np.diff(u, axis=0) / (c.Lx / c.n)
    fy[:, 1:-1] = -c.D * np.diff(u, axis=1) / (c.Ly / c.n)
    return fx, fy


def operator(c, u):
    fx, fy = flux(c, u)
    diffusion = -np.diff(fx, axis=0) / (c.Lx / c.n) - np.diff(fy, axis=1) / (c.Ly / c.n)
    reaction = c.alpha * u * (1 - u * u)
    return diffusion + reaction, reaction


def energy(c, u):
    dx = c.Lx / c.n
    dy = c.Ly / c.n
    gradient = (
        0.5
        * c.D
        * (
            np.sum(np.diff(u, axis=-2) ** 2, axis=(-2, -1)) * dy / dx
            + np.sum(np.diff(u, axis=-1) ** 2, axis=(-2, -1)) * dx / dy
        )
    )
    well = 0.25 * c.alpha * np.sum((1 - u * u) ** 2, axis=(-2, -1)) * dx * dy
    return gradient + well


def exact(c, t):
    if c.alpha == 0:
        decay = np.exp(-c.D * np.pi**2 * (1 / c.Lx**2 + 1 / c.Ly**2) * t)
        return c.bias + (initial(c) - c.bias) * decay
    if c.amplitude == 0:
        return np.full(
            (c.n, c.n), c.bias / np.sqrt(c.bias**2 + (1 - c.bias**2) * np.exp(-2 * c.alpha * t))
        )
    raise ValueError("Analytic limits only for pure diffusion or homogeneous reaction")


def solve(c):
    u = initial(c)
    history = np.empty((c.steps + 1, c.n, c.n))
    history[0] = u
    source = np.zeros(c.steps)
    area = c.Lx * c.Ly / c.n**2
    for k in range(c.steps):
        a, sa = operator(c, u)
        stage = u + c.dt * a
        b, sb = operator(c, stage)
        u = 0.5 * (u + stage + c.dt * b)
        history[k + 1] = u
        source[k] = c.dt * area * 0.5 * (sa.sum() + sb.sum())
    x, y = axes(c)
    return dict(
        x_edges=x,
        y_edges=y,
        times=np.linspace(0, c.duration, c.steps + 1),
        history=history,
        reaction_integral=source,
        energy_history=energy(c, history),
        mass_history=area * history.sum(axis=(1, 2)),
    )


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def audit(c, r):
    x, y = axes(c)
    h = r["history"]
    if (
        h.shape != (c.steps + 1, c.n, c.n)
        or not np.all(np.isfinite(h))
        or not np.array_equal(r["x_edges"], x)
        or not np.array_equal(r["y_edges"], y)
        or not np.array_equal(r["times"], np.linspace(0, c.duration, c.steps + 1))
        or not np.array_equal(h[0], initial(c))
    ):
        raise ValueError("Archived scalar grid/initial/history mismatch")
    area = c.Lx * c.Ly / c.n**2
    mass = area * h.sum(axis=(1, 2))
    E = energy(c, h)
    if not np.array_equal(mass, r["mass_history"]) or not np.array_equal(E, r["energy_history"]):
        raise ValueError("Archived mass/energy history mismatch")
    # Recompute stage source and conservative flux independently from archived
    # states, using explicit face differences rather than copied source ledger.
    source = np.empty(c.steps)
    local = 0.0
    wall = 0.0
    for k in range(c.steps):
        u = h[k]
        a, sa = operator(c, u)
        stage = u + c.dt * a
        b, sb = operator(c, stage)
        source[k] = c.dt * area * 0.5 * (sa.sum() + sb.sum())
        local = max(local, float(np.max(abs(h[k + 1] - (u + c.dt * 0.5 * (a + b))))))
        for q in (u, stage):
            fx, fy = flux(c, q)
            wall = max(wall, float(np.max(abs(np.r_[fx[0], fx[-1], fy[:, 0], fy[:, -1]]))))
    scale = c.Lx * c.Ly
    cumulative = mass[0] + np.r_[0.0, np.cumsum(source)]
    d = {
        "local_update_max": local,
        "reaction_archive_relative": rel(r["reaction_integral"], source)
        if np.any(source)
        else float(np.max(abs(r["reaction_integral"]))),
        "global_source_balance_relative": float(np.max(abs(mass - cumulative)) / scale),
        "wall_flux_max": wall,
        "bound_violation": float(max(0.0, np.max(abs(h)) - 1)),
        "energy_increase_relative": float(max(0.0, np.max(np.diff(E))) / max(abs(E[0]), 1e-30)),
        "mass_initial": float(mass[0]),
        "mass_final": float(mass[-1]),
        "integrated_reaction": float(np.sum(source)),
        "energy_initial": float(E[0]),
        "energy_final": float(E[-1]),
        "minimum": float(np.min(h)),
        "maximum": float(np.max(h)),
    }
    if c.alpha == 0 or c.amplitude == 0:
        d["analytic_relative_l2"] = rel(h[-1], exact(c, c.duration))
    return d


def learned_diagnostics(c, q, p):
    q = np.asarray(q)
    p = np.asarray(p)
    x, y = axes(c)
    xx, yy = np.meshgrid((x[:-1] + x[1:]) / 2, (y[:-1] + y[1:]) / 2, indexing="ij")
    target = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(c.n**2)))
    if (
        p.shape != (c.n**2, 2)
        or q.shape != target.shape
        or not np.allclose(q, target, rtol=1e-6, atol=1e-8)
        or not np.all(np.isfinite(p))
    ):
        raise ValueError("Full finite scalar snapshot grid required")
    a = p.reshape(c.n, c.n, 2).transpose(2, 0, 1)
    u0 = initial(c)
    # Snapshot checks only: cannot verify all intermediate source/flux.
    E = energy(c, a)
    e0 = energy(c, u0)
    delta = np.abs(a.mean(axis=(1, 2)) - u0.mean())
    maximum_source = 2 * c.alpha / (3 * np.sqrt(3))
    allowed = maximum_source * np.array([c.duration / 2, c.duration])
    return {
        "bound_violation": float(max(0.0, np.max(abs(a)) - 1)),
        "reflection_relative": rel(a, a[:, ::-1, ::-1]),
        "energy_increase_relative": float(max(0.0, E[0] - e0, E[1] - E[0]) / max(e0, 1e-30)),
        "source_change_excess": float(max(0.0, np.max(delta - allowed))),
    }
