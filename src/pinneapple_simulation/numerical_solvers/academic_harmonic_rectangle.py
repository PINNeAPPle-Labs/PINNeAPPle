"""Dimensionless mathematical harmonic Dirichlet rectangle; no physical application."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class LaplaceConfig:
    length: float = 1.2
    height: float = 1.0
    amplitude: float = 0.8
    contrast: float = 0.3
    offset: float = 0.1
    nx: int = 24
    ny: int = 24

    def __post_init__(self):
        if not (
            np.isfinite(
                [self.length, self.height, self.amplitude, self.contrast, self.offset]
            ).all()
            and 0.5 <= self.length <= 2
            and 0.5 <= self.height <= 2
            and abs(self.amplitude) <= 1
            and abs(self.contrast) <= 0.5
            and abs(self.offset) <= 0.5
            and isinstance(self.nx, int)
            and isinstance(self.ny, int)
            and 4 <= self.nx <= 256
            and 4 <= self.ny <= 256
        ):
            raise ValueError("Invalid dimensionless Laplace domain")


def coordinates(c):
    return np.meshgrid(
        np.linspace(0, c.length, c.nx + 1), np.linspace(0, c.height, c.ny + 1), indexing="xy"
    )


def exact(c, x, y):
    k = np.pi / c.length
    return (
        c.offset
        + c.contrast * x / c.length
        + c.amplitude * np.sin(k * x) * np.sinh(k * y) / np.sinh(k * c.height)
        + 0.25
        * c.amplitude
        * np.sin(2 * k * x)
        * np.sinh(2 * k * (c.height - y))
        / np.sinh(2 * k * c.height)
    )


def prescribed(c, x, y):
    boundary = c.offset + c.contrast * x / c.length
    boundary[-1] += c.amplitude * np.sin(np.pi * x[-1] / c.length)
    boundary[0] += 0.25 * c.amplitude * np.sin(2 * np.pi * x[0] / c.length)
    return boundary


def solve(c):
    x, y = coordinates(c)
    hx, hy = c.length / c.nx, c.height / c.ny
    u = prescribed(c, x, y)
    mx, my = c.nx - 1, c.ny - 1
    dx = diags([-np.ones(mx - 1), 2 * np.ones(mx), -np.ones(mx - 1)], [-1, 0, 1]) / hx**2
    dy = diags([-np.ones(my - 1), 2 * np.ones(my), -np.ones(my - 1)], [-1, 0, 1]) / hy**2
    A = kron(eye(my), dx) + kron(dy, eye(mx))
    b = np.zeros((my, mx))
    b[:, 0] += u[1:-1, 0] / hx**2
    b[:, -1] += u[1:-1, -1] / hx**2
    b[0] += u[0, 1:-1] / hy**2
    b[-1] += u[-1, 1:-1] / hy**2
    u[1:-1, 1:-1] = spsolve(A.tocsr(), b.ravel()).reshape(my, mx)
    return {"x": x, "y": y, "scalar": u}


def audit(c, r):
    x, y = coordinates(c)
    u = np.asarray(r["scalar"])
    if (
        u.shape != x.shape
        or not np.isfinite(u).all()
        or not np.array_equal(x, r["x"])
        or not np.array_equal(y, r["y"])
    ):
        raise ValueError("Invalid archived harmonic grid")
    return diagnostics(c, u)


def diagnostics(c, u):
    x, y = coordinates(c)
    u = np.asarray(u)
    if u.shape != x.shape or not np.isfinite(u).all():
        raise ValueError("Complete finite harmonic field required")
    hx, hy = c.length / c.nx, c.height / c.ny
    analytic = exact(c, x, y)
    boundary = prescribed(c, x, y)
    mask = np.ones(u.shape, bool)
    mask[1:-1, 1:-1] = False
    scale = max(float(np.max(abs(boundary[mask]))), 1.0)
    # Conservative conductance graph, with half-edge weights at the exterior.
    wx = np.full(u.shape[0], hy / hx)
    wy = np.full(u.shape[1], hx / hy)
    wx[[0, -1]] *= 0.5
    wy[[0, -1]] *= 0.5
    fx = np.diff(u, axis=1) * wx[:, None]
    fy = np.diff(u, axis=0) * wy[None, :]
    reaction = np.zeros_like(u)
    reaction[:, :-1] -= fx
    reaction[:, 1:] += fx
    reaction[:-1] -= fy
    reaction[1:] += fy
    energy = float(np.sum(fx * np.diff(u, axis=1)) + np.sum(fy * np.diff(u, axis=0)))
    boundary_work = float(u[mask] @ reaction[mask])
    bdry_flux = float(np.sum(reaction[mask]))
    return {
        "analytic_relative_l2": float(
            np.linalg.norm(u - analytic) / max(np.linalg.norm(analytic), 1e-12)
        ),
        "analytic_max_error": float(np.max(abs(u - analytic))),
        "boundary_relative": float(np.max(abs(u[mask] - boundary[mask])) / scale),
        "interior_residual_relative": float(
            np.linalg.norm(reaction[~mask]) / max(np.linalg.norm(reaction[mask]), 1e-12)
        ),
        "green_relative": abs(boundary_work - energy) / max(abs(boundary_work), abs(energy), 1e-12),
        "net_flux_relative": abs(bdry_flux) / max(float(np.sum(abs(reaction[mask]))), 1e-12),
        "maximum_principle_violation": max(
            0.0, float(u.max() - boundary[mask].max()), float(boundary[mask].min() - u.min())
        ),
        "dirichlet_energy": energy,
    }
