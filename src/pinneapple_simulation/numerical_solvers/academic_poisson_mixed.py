"""Dimensionless mathematical Poisson finite-volume rectangle.

Explicit convention -Delta u = f (outward flux -grad u dot n).
Complementary mixed x-Dirichlet/y-Neumann manufactured fields, plus all
Dirichlet unit-square sine compatibility control. Legacy compiler's
Delta u = source_fn uses the opposite source sign; no API changes.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class PoissonConfig:
    Lx: float = 1.2
    Ly: float = 1.0
    amplitude: float = 0.8
    harmonic: float = 0.2
    curvature: float = 0.18
    offset: float = 0.1
    contrast: float = 0.15
    n: int = 24
    mode: str = "mixed"

    def __post_init__(self):
        if not (
            0.7 <= self.Lx <= 1.6
            and 0.7 <= self.Ly <= 1.6
            and 0.3 <= self.amplitude <= 1.4
            and abs(self.harmonic) <= 0.4
            and abs(self.curvature) <= 0.4
            and abs(self.offset) <= 0.4
            and abs(self.contrast) <= 0.4
            and isinstance(self.n, int)
            and 6 <= self.n <= 128
            and self.mode in ("mixed", "dirichlet")
        ):
            raise ValueError("Outside declared mathematical Poisson benchmark")


def axes(c):
    return np.linspace(0, c.Lx, c.n + 1), np.linspace(0, c.Ly, c.n + 1)


def wave(c, x, y, m):
    Y = np.pi * y / c.Ly
    return np.sin(m * np.pi * x / c.Lx) * (np.cos(Y) if c.mode == "mixed" else np.sin(Y))


def exact(c, x, y):
    return (
        c.offset
        + c.contrast * x / c.Lx
        + c.curvature * (y / c.Ly) ** 2
        + c.amplitude * wave(c, x, y, 1)
        + c.harmonic * wave(c, x, y, 2)
    )


def source_negative_laplacian(c, x, y):
    k = (np.pi / c.Lx) ** 2 + (np.pi / c.Ly) ** 2
    return (
        c.amplitude * k * wave(c, x, y, 1)
        + c.harmonic * (4 * (np.pi / c.Lx) ** 2 + (np.pi / c.Ly) ** 2) * wave(c, x, y, 2)
        - 2 * c.curvature / c.Ly**2
    )


def source_laplacian(c, x, y):
    """Explicit sign conversion for the legacy compiler's Delta u = source_fn."""
    return -source_negative_laplacian(c, x, y)


def gauss_source(c):
    x, y = axes(c)
    xc = (x[:-1] + x[1:]) / 2
    yc = (y[:-1] + y[1:]) / 2
    hx = c.Lx / c.n
    hy = c.Ly / c.n
    z, w = np.polynomial.legendre.leggauss(3)
    f = np.zeros((c.n, c.n))
    for i in range(3):
        for j in range(3):
            f += (
                w[i]
                * w[j]
                * source_negative_laplacian(
                    c, xc[:, None] + hx * z[i] / 2, yc[None, :] + hy * z[j] / 2
                )
                * hx
                * hy
                / 4
            )
    return f


def independent_source(c):
    # Independent exact cell integral via elementary antiderivatives, no
    # quadrature nodes reused. Only for the declared manufactured modes.
    x, y = axes(c)
    area = c.Lx * c.Ly / c.n**2
    result = np.full((c.n, c.n), -2 * c.curvature / c.Ly**2 * area)
    for m, A in ((1, c.amplitude), (2, c.harmonic)):
        kx = m * np.pi / c.Lx
        ky = np.pi / c.Ly
        ix = -np.diff(np.cos(kx * x)) / kx
        iy = np.diff(np.sin(ky * y)) / ky if c.mode == "mixed" else -np.diff(np.cos(ky * y)) / ky
        result += A * (kx * kx + ky * ky) * ix[:, None] * iy[None, :]
    return result


def boundary(c):
    x, y = axes(c)
    xc = (x[:-1] + x[1:]) / 2
    yc = (y[:-1] + y[1:]) / 2
    # Stored boundary values in x−,x+,y−,y+ order; mixed y entries
    # are prescribed outward integrated flux densities, not scalar values.
    bx0 = exact(c, 0, yc)
    bx1 = exact(c, c.Lx, yc)
    by0 = np.zeros(c.n) if c.mode == "mixed" else exact(c, xc, 0)
    by1 = np.full(c.n, -2 * c.curvature / c.Ly) if c.mode == "mixed" else exact(c, xc, c.Ly)
    return np.stack((bx0, bx1, by0, by1))


def solve(c):
    n = c.n
    hx = c.Lx / n
    hy = c.Ly / n
    T = (hy / hx, hx / hy)
    f = gauss_source(c)
    bc = boundary(c)
    rhs = f.copy()
    rows = []
    cols = []
    vals = []
    for i, j in np.ndindex((n, n)):
        k = i * n + j
        diag = 0.0
        for axis, side in ((0, -1), (0, 1), (1, -1), (1, 1)):
            other = [i, j]
            other[axis] += side
            if 0 <= other[axis] < n:
                diag += T[axis]
                rows.append(k)
                cols.append(other[0] * n + other[1])
                vals.append(-T[axis])
            else:
                tag = 2 * axis + (side == 1)
                v = bc[tag, j if axis == 0 else i]
                if axis == 1 and c.mode == "mixed":
                    rhs[i, j] -= v * hx
                else:
                    diag += 2 * T[axis]
                    rhs[i, j] += 2 * T[axis] * v
        rows.append(k)
        cols.append(k)
        vals.append(diag)
    A = coo_matrix((vals, (rows, cols)), shape=(n * n, n * n)).tocsr()
    u = spsolve(A, rhs.ravel()).reshape(n, n)
    if not np.all(np.isfinite(u)):
        raise ValueError("Nonfinite Poisson solve")
    fx, fy = flux(c, u)
    x, y = axes(c)
    return dict(
        x_edges=x, y_edges=y, source_integral=f, boundary_data=bc, potential=u, flux_x=fx, flux_y=fy
    )


def flux(c, u):
    n = c.n
    hx = c.Lx / n
    hy = c.Ly / n
    bc = boundary(c)
    fx = np.empty((n + 1, n))
    fy = np.empty((n, n + 1))
    fx[1:-1] = -np.diff(u, axis=0) * hy / hx
    fy[:, 1:-1] = -np.diff(u, axis=1) * hx / hy
    fx[0] = (bc[0] - u[0]) * 2 * hy / hx
    fx[-1] = (u[-1] - bc[1]) * 2 * hy / hx
    if c.mode == "mixed":
        fy[:, 0] = -bc[2] * hx
        fy[:, -1] = bc[3] * hx
    else:
        fy[:, 0] = (bc[2] - u[:, 0]) * 2 * hx / hy
        fy[:, -1] = (u[:, -1] - bc[3]) * 2 * hx / hy
    return fx, fy


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def diagnostics(c, u):
    x, y = axes(c)
    xc = (x[:-1] + x[1:]) / 2
    yc = (y[:-1] + y[1:]) / 2
    f = gauss_source(c)
    bc = boundary(c)
    u = np.asarray(u)
    if u.shape != (c.n, c.n) or not np.all(np.isfinite(u)):
        raise ValueError("Full finite cell field required")
    fx, fy = flux(c, u)
    hx = c.Lx / c.n
    hy = c.Ly / c.n
    res = np.diff(fx, axis=0) + np.diff(fy, axis=1) - f
    qout = np.r_[-fx[0], fx[-1], -fy[:, 0], fy[:, -1]]
    scale = max(float(np.sum(abs(f))), float(np.sum(abs(qout))), 1e-30)
    E = float(
        np.sum(fx[1:-1] ** 2) * hx / hy
        + np.sum(fy[:, 1:-1] ** 2) * hy / hx
        + np.sum(fx[[0, -1]] ** 2) * hx / (2 * hy)
    )
    work = float(np.sum(f * u) - np.dot(-fx[0], bc[0]) - np.dot(fx[-1], bc[1]))
    if c.mode == "mixed":
        work -= float(np.dot(-fy[:, 0], u[:, 0]) + np.dot(fy[:, -1], u[:, -1]))
    else:
        E += float(np.sum(fy[:, [0, -1]] ** 2) * hy / (2 * hx))
        work -= float(np.dot(-fy[:, 0], bc[2]) + np.dot(fy[:, -1], bc[3]))
    n_error = 0.0
    if c.mode == "mixed":
        n_error = float(np.max(abs(np.r_[-fy[:, 0] - bc[2] * hx, fy[:, -1] - bc[3] * hx])))
    return {
        "analytic_relative_l2": rel(u, exact(c, xc[:, None], yc[None, :])),
        "source_integral_relative": rel(f, independent_source(c)),
        "local_flux_relative": float(np.sum(abs(res)) / scale),
        "global_flux_relative": abs(float(np.sum(qout) - np.sum(f))) / scale,
        "energy_identity_relative": abs(E - work) / max(abs(E), abs(work), 1e-30),
        "prescribed_neumann_error": n_error,
        "source_total": float(f.sum()),
        "boundary_net_flux": float(qout.sum()),
        "discrete_dirichlet_energy": E,
        "source_minus_boundary_work": work,
        "maximum_absolute_error": float(np.max(abs(u - exact(c, xc[:, None], yc[None, :])))),
    }


def audit(c, r):
    x, y = axes(c)
    if not np.array_equal(r["x_edges"], x) or not np.array_equal(r["y_edges"], y):
        raise ValueError("Archived Poisson grid mismatch")
    for key, v in (("source_integral", gauss_source(c)), ("boundary_data", boundary(c))):
        if not np.array_equal(r[key], v):
            raise ValueError(f"Archived {key} mismatch")
    fx, fy = flux(c, r["potential"])
    if not np.array_equal(fx, r["flux_x"]) or not np.array_equal(fy, r["flux_y"]):
        raise ValueError("Archived Poisson flux mismatch")
    return diagnostics(c, r["potential"])
