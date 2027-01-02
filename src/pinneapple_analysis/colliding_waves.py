"""Khan-Penrose interaction patch, dimensionless u,v >= 0, D=1-u²-v²>0.

Reference metric: doi:10.1088/2399-6528/aaaa7f eq. (3), signature reversed.
V = log(g_xx/D). The reduced vacuum equation is D V_uv - u V_v - v V_u = 0.
This benchmark solves only the polarization, not the entire spacetime.
"""
from dataclasses import dataclass

import numpy as np


def _patch(u, v):
    u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
    d = 1 - u*u - v*v
    if not (np.all(np.isfinite(d)) and np.all(d > 0) and np.all(u >= 0) and np.all(v >= 0)):
        raise ValueError("outside regular interaction patch")
    return u, v, d


def polarization(u, v):
    """Exact log polarization evaluated without subtracting near-equal roots."""
    u, v, d = _patch(u, v)
    return 2 * np.log((np.sqrt(1-u*u)+v)*(np.sqrt(1-v*v)+u)/d)


def _grid(extent, cells):
    if not isinstance(cells, int) or cells < 2 or not 0 < extent < np.sqrt(0.5):
        raise ValueError("square must lie strictly inside the interaction patch")
    return np.linspace(0, extent, cells+1)


def march(extent, cells):
    """Centered characteristic differences at cell centers, u on axis zero."""
    grid = _grid(extent, cells)
    h = grid[1]
    field = np.zeros((cells+1, cells+1))
    field[:, 0] = field[0, :] = 2*np.arctanh(grid)
    for i, u in enumerate(grid[:-1]+h/2):
        for j, v in enumerate(grid[:-1]+h/2):
            d = 1-u*u-v*v
            a, b, c = field[i, j], field[i+1, j], field[i, j+1]
            field[i+1, j+1] = (d*(b+c-a) + h/2*(u*(c-b-a)+v*(b-c-a))) / (d-h*(u+v)/2)
    return grid, field


def _features(u, v, weights):
    u, v, d = _patch(u, v)
    u, v, d = u[..., None], v[..., None], d[..., None]
    a, b, bias = weights
    z = np.tanh(a*u+b*v+bias)
    dz = 1-z*z
    phi = u*v*z
    du = v*z + u*v*a*dz
    dv = u*z + u*v*b*dz
    mixed = z + (u*a+v*b)*dz - 2*u*v*a*b*z*dz
    return phi, d*mixed-u*dv-v*du


@dataclass
class PolarizationNet:
    extent: float
    weights: np.ndarray
    output: np.ndarray

    def __call__(self, u, v):
        u, v, _ = _patch(u, v)
        if np.any(u > self.extent) or np.any(v > self.extent):
            raise ValueError("outside trained square")
        return 2*(np.arctanh(u)+np.arctanh(v)) + _features(u, v, self.weights)[0] @ self.output


def fit_polarization(extent=0.5, cells=16, width=64, seed=42):
    """Random-feature PINN. Fit only output weights with analytic PDE derivatives."""
    grid = _grid(extent, cells)
    if not isinstance(width, int) or not 0 < width <= cells**2:
        raise ValueError("invalid hidden width")
    mid = grid[:-1] + grid[1]/2
    u, v = np.meshgrid(mid, mid)
    weights = np.random.default_rng(seed).normal(size=(3, width))
    weights[:2] *= 2
    _, operator = _features(u, v, weights)
    target = 2*u/(1-v*v) + 2*v/(1-u*u)
    output = np.linalg.lstsq(operator.reshape(-1, width), target.ravel(), rcond=1e-10)[0]
    return PolarizationNet(extent, weights, output)


def compare_polarization():
    """Compare on 63x63 shifted points, independent of grid and training nodes."""
    grid, field = march(0.5, 64)
    model = fit_polarization(seed=42)
    axis = (np.arange(63) + 0.37) / 126
    u, v = axis[:, None], axis[None, :]
    exact = polarization(u, v)
    # Bilinear interpolation to the same points used by the network.
    rows = np.array([np.interp(axis, grid, row) for row in field])
    interpolated = np.array([np.interp(axis, grid, col) for col in rows.T]).T
    errors = (abs(interpolated - exact), abs(model(u, v) - exact))
    return {
        "axis": axis.tolist(),
        "metrics": [{"method": name, "max_abs": float(err.max()),
                     "rmse": float(np.sqrt(np.mean(err**2))),
                     "diagonal": np.diag(err).tolist()}
                    for name, err in zip(("FD 64 + bilinear", "PINN 64"), errors)]
    }
