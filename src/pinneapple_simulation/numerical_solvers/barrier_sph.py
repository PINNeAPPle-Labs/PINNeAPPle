"""Reproducible 3D WCSPH dam release with three fixed slip obstacles (SI)."""

import numpy as np
import torch
from scipy.spatial import cKDTree

from .sph import _poly6, _spiky_grad

BOX = np.array([2.4, 1.2, 1.0])
DX = 0.06
DT = 0.0006


def barriers():
    """Return counterclockwise footprints and heights in metres."""
    t = np.arange(48)*np.pi/24
    circle = np.column_stack((np.cos(t), np.sin(t)))*0.135 + [0.93, 0.40]
    wedge = np.array([[1.15, 0.87], [1.54, 0.62], [1.54, 1.08]])
    baffle = np.array([[1.68, 0.13], [1.79, 0.09], [1.98, 0.59], [1.87, 0.63]])
    return [(circle, 0.50), (wedge, 0.39), (baffle, 0.31)]


def faces(poly, height):
    edges = np.roll(poly, -1, axis=0)-poly
    normals = np.column_stack((edges[:, 1], -edges[:, 0], np.zeros(len(edges))))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    offsets = (normals[:, :2]*poly).sum(axis=1)
    return np.vstack((normals, [0, 0, 1])), np.r_[offsets, height]


def contact(x, v, geometry, radius):
    """Project onto nearest expanded face. Corners are conservative miters."""
    normals, offsets = geometry
    gap = x @ normals.T - offsets
    side = gap.argmax(axis=1)
    clearance = gap[np.arange(len(x)), side]
    hit = clearance < radius
    normal = normals[side[hit]]
    x[hit] += (radius-clearance[hit, None])*normal
    v[hit] -= np.minimum(0., (v[hit]*normal).sum(axis=1))[:, None]*normal


def release(*, steps=2400, stride=20):
    """Yield time, xyz and velocity. No LDD pressure projection in this benchmark."""
    if steps < 0 or stride < 1:
        raise ValueError("invalid output schedule")
    x = (np.indices((9, 20, 13)).reshape(3, -1).T + 0.5)*DX
    v = np.zeros_like(x)
    geometry = [faces(*pair) for pair in barriers()]
    n = len(x)
    h, c, rho0 = 1.9*DX, 25., 1000.
    mass = rho0*DX**3
    self_weight = _poly6(torch.zeros(1, dtype=torch.float64), h, dim=3).item()
    radius = DX/2
    yield 0., x.copy(), v.copy()
    for step in range(1, steps+1):
        i, j = cKDTree(x).query_pairs(h, output_type="ndarray").T
        delta = x[i]-x[j]
        r2 = (delta*delta).sum(axis=1)
        r = np.sqrt(r2)
        if (r < 1e-10).any():
            raise ArithmeticError("coincident sites")
        rt = torch.from_numpy(r)
        w = _poly6(rt, h, dim=3).numpy()
        rho = mass*(self_weight + np.bincount(i, w, n) + np.bincount(j, w, n))
        p = rho0*c*c/7*np.maximum((rho/rho0)**7-1, 0)/rho**2
        grad = _spiky_grad(torch.from_numpy(delta), rt, h, dim=3).numpy()
        approach = np.minimum(((v[i]-v[j])*delta).sum(axis=1), 0)
        viscosity = -0.12*c*h*approach/((r2+0.01*h*h)*0.5*(rho[i]+rho[j]))
        pair = -mass*(p[i]+p[j]+viscosity)[:, None]*grad
        pair += (0.15*c*c/DX*np.maximum(0.85-r/DX, 0)/r)[:, None]*delta
        acc = np.column_stack([np.bincount(i, a, n)-np.bincount(j, a, n) for a in pair.T])
        acc[:, 2] -= 9.81
        v += DT*acc
        if not np.isfinite(v).all() or DT*np.linalg.norm(v, axis=1).max() >= radius:
            raise ArithmeticError("unsafe contact displacement")
        x += DT*v
        for solid in geometry:
            contact(x, v, solid, radius)
        v[(x < radius) | (x > BOX-radius)] = 0.
        np.clip(x, radius, BOX-radius, out=x)
        if step % stride == 0 or step == steps:
            yield step*DT, x.copy(), v.copy()
