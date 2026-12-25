"""Academic weakly singular logarithmic Fredholm product integration.

K(x,s)=log|x-s| on [0,L]. P1 cell interpolation integrated analytically
against the logarithm, including self cells and endpoints. No epsilon,
pointwise diagonal substitution, or omitted singular cell. Legacy L=1,
linear manufactured solution recovered; quadratic extension tests order.
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad


@dataclass(frozen=True)
class LogFredholmConfig:
    length: float = 1.0
    a: float = 1.0
    b: float = 0.5
    curvature: float = 0.0
    lam: float = 0.5
    cells: int = 32

    def __post_init__(self):
        if not (
            0.75 <= self.length <= 1.25
            and 0.6 <= self.a <= 1.5
            and -0.4 <= self.b <= 1.0
            and -0.3 <= self.curvature <= 0.4
            and -0.45 <= self.lam <= 0.85
            and isinstance(self.cells, int)
            and 4 <= self.cells <= 256
        ):
            raise ValueError("Outside academic logarithmic-kernel benchmark")


def primitive(z, k):
    """Integral z^k log|z|, continuous extension zero at the origin."""
    z = np.asarray(z, float)
    log = np.log(np.where(z == 0, 1.0, abs(z)))
    p = k + 1
    return z**p * (log / p - 1 / p**2)


def exact(c, x):
    x = np.asarray(x)
    return c.a + c.b * x + c.curvature * x * x


def moments(c, x):
    x = np.asarray(x)
    m0 = primitive(c.length - x, 0) - primitive(-x, 0)
    t1 = primitive(c.length - x, 1) - primitive(-x, 1)
    t2 = primitive(c.length - x, 2) - primitive(-x, 2)
    return m0, t1 + x * m0, t2 + 2 * x * t1 + x * x * m0


def source(c, x):
    m0, m1, m2 = moments(c, x)
    return exact(c, x) - c.lam * (c.a * m0 + c.b * m1 + c.curvature * m2)


def matrix(c):
    x = np.linspace(0, c.length, c.cells + 1)
    h = c.length / c.cells
    z = x[None, :] - x[:, None]
    I0 = np.diff(primitive(z, 0), axis=1)
    I1 = np.diff(primitive(z, 1), axis=1) + x[:, None] * I0
    right = (I1 - x[None, :-1] * I0) / h
    K = np.zeros((len(x), len(x)))
    K[:, :-1] += I0 - right
    K[:, 1:] += right
    A = np.eye(len(x)) - c.lam * K
    return x, K, A


def solve(c):
    x, K, A = matrix(c)
    cond = float(np.linalg.cond(A))
    if not np.isfinite(cond) or cond > 1e4:
        raise ValueError("Discrete logarithmic Fredholm system ill-conditioned")
    f = source(c, x)
    u = np.linalg.solve(A, f)
    q = np.linspace(0, c.length, 129)
    y = np.interp(q, x, u)
    return dict(
        nodes=x,
        kernel_weights=K,
        system=A,
        rhs=f,
        nodal_solution=u,
        query=q,
        field=y,
        condition=np.array(cond),
    )


def singular_quad(x, knots, fn):
    """Independent adaptive integration, splitting all knot cells and x.

    Integrate log(t) with QUADPACK algebraic-log weight on self-cell
    pieces only; other cells are ordinary smooth adaptive integrals.
    """
    boundaries = np.unique(np.r_[knots, x])
    value = 0.0
    for left, h in zip(boundaries[:-1], boundaries[1:], strict=True):
        if h <= left:
            continue
        if left == x:
            z = quad(
                lambda t: float(fn(x + t)),
                0,
                h - x,
                weight="alg-loga",
                wvar=(0.0, 0.0),
                epsabs=1e-11,
                epsrel=1e-11,
            )[0]
        elif h == x:
            z = quad(
                lambda t: float(fn(x - t)),
                0,
                x - left,
                weight="alg-loga",
                wvar=(0.0, 0.0),
                epsabs=1e-11,
                epsrel=1e-11,
            )[0]
        else:
            z = quad(
                lambda s: np.log(abs(x - s)) * float(fn(s)), left, h, epsabs=1e-11, epsrel=1e-11
            )[0]
        value += z
    return value


def audit(c, r):
    x, K, A = matrix(c)
    f = source(c, x)
    q = np.linspace(0, c.length, 129)
    for key, val in (("nodes", x), ("kernel_weights", K), ("system", A), ("rhs", f), ("query", q)):
        if not np.array_equal(r[key], val):
            raise ValueError(f"Log product-integration {key} archive mismatch")
    u = r["nodal_solution"]
    if u.shape != x.shape or not np.all(np.isfinite(u)):
        raise ValueError("Invalid nodal logarithmic Fredholm solution")
    y = np.interp(q, x, u)
    if not np.array_equal(y, r["field"]):
        raise ValueError("Log Fredholm query archive mismatch")
    cond = float(np.linalg.cond(A))
    if not np.array_equal(r["condition"], np.array(cond)):
        raise ValueError("Log Fredholm condition evidence mismatch")
    # Independent source and solution checks: include endpoints and off-grid points.
    s = c.length * np.array([0.0, 0.031, 0.113, 0.249, 0.37, 0.509, 0.623, 0.77, 0.891, 0.963, 1.0])
    integ = np.array([singular_quad(z, x, lambda t: np.interp(t, x, u)) for z in s])
    true_integ = np.array(
        [singular_quad(z, np.array([0.0, c.length]), lambda t: exact(c, t)) for z in s]
    )
    source_error = float(np.max(abs(exact(c, s) - c.lam * true_integ - source(c, s))))
    residual = np.interp(s, x, u) - source(c, s) - c.lam * integ
    ref = exact(c, q)
    m0, m1, _ = moments(c, x)
    return {
        "linear_system_relative": float(np.linalg.norm(A @ u - f) / max(np.linalg.norm(f), 1e-30)),
        "independent_residual_relative": float(
            np.linalg.norm(residual) / max(np.linalg.norm(exact(c, s)), 1e-30)
        ),
        "exact_relative_l2": float(np.linalg.norm(y - ref) / max(np.linalg.norm(ref), 1e-30)),
        "exact_max_absolute": float(np.max(abs(y - ref))),
        "constant_moment_max": float(np.max(abs(K.sum(axis=1) - m0))),
        "linear_moment_max": float(np.max(abs(K @ x - m1))),
        "independent_source_max": source_error,
        "condition": cond,
        "self_weight_max_abs": float(np.max(abs(np.diag(K)))),
    }


def learned_residual(c, q, pred):
    q = np.asarray(q)
    pred = np.asarray(pred)
    if (
        q.shape != (129,)
        or not np.allclose(q, np.linspace(0, c.length, 129), rtol=1e-6, atol=1e-8)
        or pred.shape != (129,)
        or not np.all(np.isfinite(pred))
    ):
        raise ValueError("Complete finite learned mathematical grid required")
    sample = q[[0, 7, 19, 32, 47, 64, 79, 96, 112, 123, 128]]
    ref = source(c, sample)
    integral = np.array([singular_quad(z, q, lambda t: np.interp(t, q, pred)) for z in sample])
    r = np.interp(sample, q, pred) - ref - c.lam * integral
    return float(np.linalg.norm(r) / max(np.linalg.norm(ref), 1e-30))
