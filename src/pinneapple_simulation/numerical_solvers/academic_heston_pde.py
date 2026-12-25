"""Academic synthetic Heston normalized call PDE; not market data/advice.

Log coordinate x=log(S/K), remaining mathematical time tau, variance v.
Explicit truncated Dirichlet x sides (not legacy upper delta BC), reflecting
variance upper ghost, degenerate drift at v=0; correlated mixed term.
Crank–Nicolson with Rannacher startup, independent characteristic quadrature.
"""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import splu
from scipy.special import ndtr


@dataclass(frozen=True)
class HestonConfig:
    kappa: float = 1.9
    theta: float = 0.045
    sigma_v: float = 0.26
    rho: float = -0.5
    r: float = 0.025
    maturity: float = 0.75
    v_max: float = 0.48
    x_min: float = -3.0
    x_max: float = 2.0
    nx: int = 80
    nv: int = 40
    steps: int = 120

    def __post_init__(self):
        if not (
            1.2 <= self.kappa <= 2.8
            and 0.03 <= self.theta <= 0.07
            and 0 <= self.sigma_v <= 0.34
            and -0.8 <= self.rho <= 0.4
            and 0 <= self.r <= 0.06
            and 0.3 <= self.maturity <= 1.3
            and 0.32 <= self.v_max <= 0.9
            and -5 <= self.x_min <= -2
            and 1.5 <= self.x_max <= 3.5
            and 20 <= self.nx <= 320
            and 10 <= self.nv <= 160
            and 20 <= self.steps <= 960
        ):
            raise ValueError("Outside academic synthetic benchmark domain")
        if 2 * self.kappa * self.theta < self.sigma_v**2:
            raise ValueError("This benchmark excludes non-Feller parameter regimes")


def operator(c):
    x = np.linspace(c.x_min, c.x_max, c.nx + 1)
    v = np.linspace(0, c.v_max, c.nv + 1)
    dx = x[1] - x[0]
    dv = v[1] - v[0]
    shape = (c.nx - 1, c.nv + 1)
    n = np.prod(shape)
    rows = []
    cols = []
    vals = []
    low = np.zeros(n)
    high = np.zeros(n)
    for i in range(1, c.nx):
        for j, vv in enumerate(v):
            row = (i - 1) * shape[1] + j

            def add(di, dj, z, row=row, i=i, j=j):
                ii = i + di
                jj = j + dj
                if jj > c.nv:
                    jj = c.nv - 1
                if ii == 0:
                    low[row] += z
                elif ii == c.nx:
                    high[row] += z
                else:
                    rows.append(row)
                    cols.append((ii - 1) * shape[1] + jj)
                    vals.append(z)

            ax = 0.5 * vv / dx**2
            bx = (c.r - 0.5 * vv) / (2 * dx)
            av = 0.5 * c.sigma_v**2 * vv / dv**2
            bv = c.kappa * (c.theta - vv) / (2 * dv)
            # Degenerate v=0: no diffusion/mixed term, forward generator drift.
            if j == 0:
                add(1, 0, c.r / dx)
                add(0, 1, 2 * bv)
                add(0, 0, -c.r / dx - 2 * bv - c.r)
                continue
            # Switch only the drift discretization where centered axial
            # coefficients would be negative. The mixed stencil is still
            # centered; no blanket monotonicity claim for correlated PDE.
            xp, xm = (
                (ax + bx, ax - bx)
                if ax >= abs(bx)
                else (ax + 2 * max(bx, 0.0), ax + 2 * max(-bx, 0.0))
            )
            if j == c.nv:
                vp = vm = av
            else:
                vp, vm = (
                    (av + bv, av - bv)
                    if av >= abs(bv)
                    else (av + 2 * max(bv, 0.0), av + 2 * max(-bv, 0.0))
                )
            add(1, 0, xp)
            add(-1, 0, xm)
            add(0, 0, -xp - xm - vp - vm - c.r)
            add(0, 1, vp)
            add(0, -1, vm)
            if j < c.nv:
                mix = c.rho * c.sigma_v * vv / (4 * dx * dv)
                for di, dj, z in ((1, 1, mix), (1, -1, -mix), (-1, 1, -mix), (-1, -1, mix)):
                    add(di, dj, z)
            # At vmax ghost reflection makes mixed derivative and variance drift zero.
    A = coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsc()
    return x, v, A, low, high


def boundary(c, t):
    return 0.0, np.exp(c.x_max) - np.exp(-c.r * t)


def solve(c):
    x, v, A, lo, hi = operator(c)
    t = np.linspace(0, c.maturity, c.steps + 1)
    dt = c.maturity / c.steps
    E = eye(A.shape[0], format="csc")
    lu = splu(E - dt / 2 * A)
    B = E + dt / 2 * A
    u = np.tile(np.maximum(np.exp(x) - 1, 0)[:, None], (1, len(v)))
    U = np.empty((len(t), *u.shape))
    U[0] = u
    z = u[1:-1].ravel()

    def f(t):
        left, right = boundary(c, t)
        return lo * left + hi * right

    half = lu.solve(z + dt / 2 * f(dt / 2))
    z = lu.solve(half + dt / 2 * f(dt))
    for k in range(1, len(t)):
        if k > 1:
            z = lu.solve(B @ z + dt / 2 * (f(t[k - 1]) + f(t[k])))
        U[k, 1:-1] = z.reshape(c.nx - 1, c.nv + 1)
        U[k, 0], U[k, -1] = boundary(c, t[k])
    return dict(x=x, v=v, tau=t, value=U, startup_half=half)


def deterministic(c, x, v, tau):
    x, v = np.broadcast_arrays(x, v)
    w = c.theta * tau + (v - c.theta) * (-np.expm1(-c.kappa * tau)) / c.kappa
    if tau == 0:
        return np.maximum(np.exp(x) - 1, 0)
    root = np.sqrt(np.maximum(w, 1e-30))
    d1 = (x + c.r * tau + w / 2) / root
    return np.exp(x) * ndtr(d1) - np.exp(-c.r * tau) * ndtr(d1 - root)


def characteristic(c, x, v, tau, n=192, upper=220.0):
    """Independent characteristic inversion for synthetic normalized call.
    Fixed Gauss-Legendre quadrature; compare n/upper separately for truncation.
    """
    x, v = np.broadcast_arrays(x, v)
    if c.sigma_v == 0:
        return deterministic(c, x, v, tau)
    z, w = np.polynomial.legendre.leggauss(n)
    z = (z + 1) * upper / 2
    w = w * upper / 2

    def phi(u):
        b = c.kappa - c.rho * c.sigma_v * 1j * u
        d = np.sqrt(b * b + c.sigma_v**2 * (u * u + 1j * u))
        g = (b - d) / (b + d)
        ed = np.exp(-d * tau)
        C = c.kappa * c.theta / c.sigma_v**2 * ((b - d) * tau - 2 * np.log((1 - g * ed) / (1 - g)))
        D = (b - d) / c.sigma_v**2 * (1 - ed) / (1 - g * ed)
        return np.exp(1j * u * (x[..., None] + c.r * tau) + C + D * v[..., None])

    p2 = 0.5 + np.sum(w * np.real(phi(z) / (1j * z)), axis=-1) / np.pi
    p1 = (
        0.5
        + np.sum(w * np.real(phi(z - 1j) / (np.exp(x[..., None] + c.r * tau) * 1j * z)), axis=-1)
        / np.pi
    )
    return np.exp(x) * p1 - np.exp(-c.r * tau) * p2


def audit(c, r):
    x, v, A, lo, hi = operator(c)
    t = np.linspace(0, c.maturity, c.steps + 1)
    for key, z in (("x", x), ("v", v), ("tau", t)):
        if not np.array_equal(r[key], z):
            raise ValueError(f"Heston archive axes {key} mismatch")
    U = r["value"]
    half = r["startup_half"]
    if (
        U.shape != (len(t), len(x), len(v))
        or not np.all(np.isfinite(U))
        or half.shape != (A.shape[0],)
    ):
        raise ValueError("Invalid academic Heston field")
    init = np.tile(np.maximum(np.exp(x) - 1, 0)[:, None], (1, len(v)))
    if not np.array_equal(U[0], init):
        raise ValueError("Payoff archive mismatch")
    dt = c.maturity / c.steps
    z = U[:, 1:-1].reshape(len(t), -1)

    def f(q):
        left, right = boundary(c, q)
        return lo * left + hi * right

    res = max(
        np.max(abs(half - z[0] - dt / 2 * (A @ half + f(dt / 2)))),
        np.max(abs(z[1] - half - dt / 2 * (A @ z[1] + f(dt)))),
    )
    for k in range(2, len(t)):
        res = max(
            res,
            np.max(abs(z[k] - z[k - 1] - dt / 2 * (A @ (z[k] + z[k - 1]) + f(t[k]) + f(t[k - 1])))),
        )
    boundary_err = max(
        np.max(abs(U[:, 0])), np.max(abs(U[:, -1] - (np.exp(c.x_max) - np.exp(-c.r * t))[:, None]))
    )
    intrinsic = np.maximum(np.exp(x)[None, :, None] - np.exp(-c.r * t)[:, None, None], 0)
    lower = float(max(0.0, np.max(intrinsic - U)))
    upper = float(max(0.0, np.max(U - np.exp(x)[None, :, None])))
    # Analytic reference on fixed interior points, not fitted from this PDE.
    xx, vv = np.meshgrid(np.array([-0.35, 0.0, 0.35]), np.array([0.03, 0.06, 0.10]), indexing="ij")
    qs = np.column_stack((xx.ravel(), vv.ravel()))
    errors = []
    absolute = []
    quad = []
    for k in (c.steps // 2, c.steps):
        numerical = RegularGridInterpolator((x, v), U[k])(qs)
        ref = characteristic(c, qs[:, 0], qs[:, 1], t[k])
        ref2 = characteristic(c, qs[:, 0], qs[:, 1], t[k], n=256, upper=320.0)
        errors.append(float(np.linalg.norm(numerical - ref2) / max(np.linalg.norm(ref2), 1e-30)))
        absolute.append(float(np.max(abs(numerical - ref2))))
        quad.append(float(np.max(abs(ref - ref2))))
    return {
        "weak_step_max": float(res),
        "boundary_max": float(boundary_err),
        "lower_bound_violation": lower,
        "upper_bound_violation": upper,
        "interior_l2": max(errors),
        "interior_absolute": max(absolute),
        "quadrature_difference": max(quad),
        "terminal_atm": float(RegularGridInterpolator((x, v), U[-1])([[0.0, 0.045]])[0]),
        "upper_variance_one_sided_max": float(
            np.max(abs(U[:, :, -1] - U[:, :, -2])) / (v[1] - v[0])
        ),
    }
