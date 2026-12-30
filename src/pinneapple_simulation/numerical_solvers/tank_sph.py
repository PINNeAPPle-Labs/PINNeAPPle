"""CPU 2D WCSPH benchmarks with optional discrete slip-wall projection.

Uses SPHSolver's poly6, spiky and Tait conventions, with pressure clipped
at zero, approaching-pair artificial viscosity and inelastic box contact.
"""

import numpy as np
import torch
from .sph import _poly6, _spiky_grad
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from ..meshless.projection import slip_project


def tank(case, *, steps=3600, stride=30, dx=0.025, dt=0.00035, project_every=90):
    """Yield time, positions and velocities in SI units. Box is 1.6 x 0.9 m."""
    if case not in ("dam_break", "sloshing", "reservoir"):
        raise ValueError("unknown tank")
    if not 0 < dx <= 0.05 or not 0 < dt <= 0.02*dx or steps < 0 or stride < 1 or project_every < 0:
        raise ValueError("invalid spacing, timestep or iteration controls")
    size = np.array([1.6, 0.9])
    width, depth = (0.45, 0.70) if case == "dam_break" else (1.6, 0.30)
    x = (np.indices((round(width/dx), round(depth/dx))).reshape(2, -1).T + 0.5)*dx
    v = np.zeros_like(x)
    h, c, rho0 = 2.2*dx, 25., 1000.
    mass = rho0*dx**2
    lo, hi = dx/2, size-dx/2
    n = len(x)
    yield 0., x.copy(), v.copy()
    for step in range(1, steps+1):
        i, j = cKDTree(x).query_pairs(h, output_type="ndarray").T
        delta = x[i]-x[j]
        r2 = (delta**2).sum(axis=1)
        r = np.sqrt(r2)
        if (r < 1e-10).any():
            raise ArithmeticError("overlapping particles")
        kernel = 4/(np.pi*h**2)
        w = _poly6(torch.from_numpy(r), h, dim=2).numpy()
        rho = mass*(kernel + np.bincount(i, w, n) + np.bincount(j, w, n))
        pressure = rho0*c*c/7*np.maximum((rho/rho0)**7-1, 0)
        grad = _spiky_grad(torch.from_numpy(delta), torch.from_numpy(r), h, dim=2).numpy()
        approach = np.minimum(((v[i]-v[j])*delta).sum(axis=1), 0)
        viscosity = -0.12*c*h*approach/((r2+0.01*h*h)*0.5*(rho[i]+rho[j]))
        p = pressure/rho**2
        pair = -mass*(p[i]+p[j]+viscosity)[:, None]*grad
        # Short-range contact keeps particles separated at truncated supports.
        pair += (0.15*c*c/dx*np.maximum(0.85-r/dx, 0)/r)[:, None]*delta
        acc = np.column_stack([np.bincount(i, a, n)-np.bincount(j, a, n) for a in pair.T])
        acc[:, 1] -= 9.81
        if case == "sloshing":
            acc[:, 0] += 1.6*np.sin(3.2*step*dt)
        v += dt*acc
        if project_every and step % project_every == 0:
            # SPH divergence of velocity differences, constant reference volume.
            rows, cols = np.r_[i, j, i, j], np.r_[j, i, i, j]
            g = [csr_matrix((dx**2*np.r_[a, -a, -a, a], (rows, cols)), shape=(n, n))
                 for a in grad.T]
            fixed = (x <= lo+1e-9) | (x >= hi-1e-9)
            v = slip_project(g, v, fixed, interior=rho > 0.92*rho0, tol=1e-6)
        x += dt*v
        v[(x < lo) | (x > hi)] = 0
        np.clip(x, lo, hi, out=x)
        if step % stride == 0 or step == steps:
            if not np.isfinite(x).all() or not np.isfinite(v).all():
                raise ArithmeticError("nonfinite state")
            yield step*dt, x.copy(), v.copy()
