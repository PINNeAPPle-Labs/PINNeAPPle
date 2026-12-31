"""Synthetic steady, one-way conjugate heat transfer in a strip-fin cell.

Constant properties, dimensionless temperature. Fluid momentum from mmhx.cell,
energy in fluid and fins on the same voxel grid. No radiation or contact
resistance. Wall plates at theta=1, cold inflow at theta=0. Periodic lateral
boundary. The x-periodic velocity is cut at the inlet and outlet for energy.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .mmhx import cell


def energy(flow, conductivity=16., pr=.71):
    if conductivity not in (16, 320) or not .1 <= pr <= 10:
        raise ValueError("Unsupported material or Pr")
    solid = np.array(flow["solid"], bool)[1:-1]
    u = np.array(flow["velocity_xyz"])[1:-1]
    grid = np.arange(solid.size).reshape(solid.shape)
    # k/k_air. All coefficients in lattice units divided by k_air.
    k = np.where(solid.ravel(), conductivity/.026, 1.)
    edges = []
    for axis in range(3):
        left = grid if axis == 1 else grid.take(range(grid.shape[axis]-1), axis)
        right = np.roll(grid, -1, axis=axis).ravel()[left]
        edges.append((left.ravel(), right.ravel(), 2-axis))
    a, b, component = (np.concatenate(v) for v in zip(*[
        (l, r, np.full(len(l), j)) for l, r, j in edges]))
    # Project interpolated face fluxes onto a conservative periodic graph.
    first, last = grid[:, :, 0].ravel(), grid[:, :, -1].ravel()
    left, right = np.r_[a, last], np.r_[b, first]
    axis = np.r_[component, np.zeros(len(last), int)]
    moving = ~(solid.ravel()[left] | solid.ravel()[right])
    ids = grid[~solid]
    link = np.arange(len(left))
    inc = sparse.csr_matrix((np.r_[np.ones(len(left)), -np.ones(len(left))],
                             (np.r_[left, right], np.r_[link, link])),
                            shape=(solid.size, len(left)))[ids[1:]][:, moving]
    vel = u.reshape(-1, 3)
    raw = ((vel[left, axis] + vel[right, axis])*.5)[moving]
    flux = np.zeros(len(left))
    flux[moving] = (raw-inc.T @ spsolve(inc @ inc.T, inc @ raw))*pr/.1
    # Harmonic face conductivity enforces a single flux across the interface.
    adv = flux[:len(a)]
    g = 2*k[a]*k[b]/(k[a]+k[b])
    f, r = g+np.maximum(adv, 0), g+np.maximum(-adv, 0)
    matrix = sparse.csr_matrix((np.r_[f, -f, r, -r],
                                (np.r_[a,b,b,a], np.r_[a,a,b,b])),
                               shape=(solid.size,)*2)
    plates = np.r_[grid[0].ravel(), grid[-1].ravel()]
    rhs = np.zeros(solid.size)
    rhs[plates] = 2*k[plates]
    diag = rhs.copy()
    border = flux[len(a):]
    diag[last] += np.maximum(border, 0)
    diag[first] += np.maximum(-border, 0)
    # Danckwerts entry: prescribe incoming total enthalpy at theta=0,
    # avoiding a temperature jump at the hot plate / inlet junction.
    t = spsolve(matrix+sparse.diags(diag), rhs)
    source = float(rhs @ (1-t))
    sink = float((diag-rhs) @ t)
    if not np.isfinite(t).all() or t.min() < -1e-7 or t.max() > 1.0000001:
        raise ArithmeticError("Nonphysical temperature")
    return dict(theta=t.reshape(grid.shape), imbalance=abs(source-sink)/source,
                heat=source, fluid_mean=float(t[ids].mean()))


def study(thickness=1, scale=1, strip=10, offset=6, conductivity=16):
    flow = cell(thickness, scale=scale, strip=strip, offset=offset)
    if flow["change"] >= 1e-7:
        raise ArithmeticError("Flow has not converged")
    result = energy(flow, conductivity)
    # Dimensional power per K scales with voxel pitch, not voxel count.
    result.update(w_per_k=result["heat"]*.026*.0002/scale,
                  cells=result["theta"].size, flow_change=flow["change"])
    return result


def refinement():
    """Run both grids offline and return only scalar evidence for the UI."""
    rows = []
    for width in (1, 2, 3):
        for scale in (1, 2):
            for k in (16, 320):
                r = study(width, scale, conductivity=k)
                r.pop("theta")
                rows.append(dict(width=width, scale=scale, k=k, **r))
    return rows
