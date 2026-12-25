"""Academic rank-one Fredholm second-kind reference, genuine Nyström solve.

Kernel K(x,s)=x*s on [0,L], with L=1 recovering legacy. Legacy exp(x) case exactly recovered for
amplitude=exponent=1, perturbation=0. A nonzero independent source
perturbation reveals amplification near the continuous singularity lambda=3/L^3.
"""

from dataclasses import dataclass
from math import factorial

import numpy as np
from scipy.integrate import simpson


@dataclass(frozen=True)
class FredholmConfig:
    length: float = 1.0
    amplitude: float = 1.0
    exponent: float = 1.0
    lam: float = 0.5
    perturbation: float = 0.0
    order: int = 12
    rule: str = "gauss"

    def __post_init__(self):
        if not (
            0.8 <= self.length <= 1.2
            and 0.6 <= self.amplitude <= 1.5
            and 0.4 <= self.exponent <= 1.6
            and -2 <= self.lam <= 4.5
            and -0.15 <= self.perturbation <= 0.15
            and isinstance(self.order, int)
            and 2 <= self.order <= 256
            and self.rule in ("gauss", "trapezoid")
        ):
            raise ValueError("Outside declared mathematical Fredholm benchmark")

    @property
    def gap(self):
        return 1 - self.lam * self.length**3 / 3.0


def exp_moment(beta):
    """Exact integral of s exp(beta*s) from 0 to 1, stable near zero."""
    if abs(beta) < 1e-4:
        return sum(beta**k / factorial(k) / (k + 2) for k in range(8))
    return ((beta - 1) * np.exp(beta) + 1) / beta**2


def source(c, x):
    x = np.asarray(x)
    return (
        c.amplitude * np.exp(c.exponent * x)
        - c.lam * c.amplitude * c.length**2 * exp_moment(c.exponent * c.length) * x
        + c.perturbation * x
    )


def exact(c, x):
    if abs(c.gap) < 1e-8:
        raise ValueError("Continuous Fredholm equation singular/nonunique or incompatible")
    return c.amplitude * np.exp(c.exponent * np.asarray(x)) + c.perturbation * np.asarray(x) / c.gap


def quadrature(c):
    if c.rule == "gauss":
        z, w = np.polynomial.legendre.leggauss(c.order)
        return c.length * (z + 1) / 2, w * c.length / 2
    x = np.linspace(0, c.length, c.order + 1)
    w = np.ones(c.order + 1) * c.length / c.order
    w[[0, -1]] *= 0.5
    return x, w


def condition_guard(c):
    gap = abs(c.gap)
    if gap < 1e-8:
        raise ValueError("Continuous singular/near-singular lambda=3/L^3; no unique stable solve")
    cond = max(1.0, gap) / min(1.0, gap)
    if cond > 1e4:
        raise ValueError("Continuous condition number exceeds 1e4 screen")
    return cond


def solve(c):
    condition_guard(c)
    x, w = quadrature(c)
    q = np.sqrt(w) * x
    B = np.eye(len(x)) - c.lam * np.outer(q, q)
    eig = 1 - c.lam * np.dot(q, q)
    if abs(eig) < 1e-12 or max(1.0, abs(eig)) / min(1.0, abs(eig)) > 1e4:
        raise ValueError("Discrete quadrature system singular/ill-conditioned")
    # Solve the weighted symmetric Nyström system, not analytic answer.
    b = np.sqrt(w) * source(c, x)
    z = np.linalg.solve(B, b)
    u = z / np.sqrt(w)
    moment = float(np.dot(w * x, u))
    query = np.linspace(0, c.length, 129)
    value = source(c, query) + c.lam * query * moment
    return dict(
        nodes=x,
        weights=w,
        weighted_matrix=B,
        weighted_rhs=b,
        weighted_solution=z,
        nodal_solution=u,
        query=query,
        field=value,
        moment=np.array(moment),
    )


def audit(c, r):
    x, w = quadrature(c)
    q = np.sqrt(w) * x
    B = np.eye(len(x)) - c.lam * np.outer(q, q)
    b = np.sqrt(w) * source(c, x)
    query = np.linspace(0, c.length, 129)
    for key, val in (
        ("nodes", x),
        ("weights", w),
        ("weighted_matrix", B),
        ("weighted_rhs", b),
        ("query", query),
    ):
        if not np.array_equal(r[key], val):
            raise ValueError(f"Archived Nyström {key} mismatch")
    z = r["weighted_solution"]
    u = r["nodal_solution"]
    if z.shape != x.shape or not np.all(np.isfinite(z)) or not np.array_equal(z / np.sqrt(w), u):
        raise ValueError("Invalid Nyström nodal solution")
    moment = float(np.dot(w * x, u))
    field = source(c, query) + c.lam * query * moment
    if not np.array_equal(r["moment"], np.array(moment)) or not np.array_equal(r["field"], field):
        raise ValueError("Nyström moment or reconstructed field mismatch")
    condition = condition_guard(c)
    eig = 1 - c.lam * np.dot(q, q)
    cond_actual = float(np.linalg.cond(B))
    discrete = max(1.0, abs(eig)) / min(1.0, abs(eig))
    # Independent dense-system residual and high-order continuous integral
    # evaluated from reconstructed Nyström function, not copied node weights.
    z2, w2 = np.polynomial.legendre.leggauss(80)
    s = c.length * (z2 + 1) / 2
    f = source(c, s) + c.lam * s * moment
    m2 = float(np.dot(w2 * c.length / 2 * s, f))
    res = field - source(c, query) - c.lam * query * m2
    ref = exact(c, query)
    scale = max(np.linalg.norm(ref), 1e-30)
    return {
        "discrete_residual_relative": float(
            np.linalg.norm(B @ z - b) / max(np.linalg.norm(b), 1e-30)
        ),
        "continuous_residual_relative": float(np.linalg.norm(res) / scale),
        "exact_relative_l2": float(np.linalg.norm(field - ref) / scale),
        "exact_max_absolute": float(np.max(abs(field - ref))),
        "quadrature_weight_error": float(abs(w.sum() - c.length)),
        "quadrature_second_moment_error": float(abs(np.dot(w, x * x) - c.length**3 / 3)),
        "continuous_condition": float(condition),
        "discrete_condition": cond_actual,
        "condition_formula_relative": abs(cond_actual - discrete) / discrete,
        "moment_discrepancy": float(abs(moment - m2)),
        "perturbation_gain": float(1 / c.gap),
        "continuum_compatibility_moment": float(
            c.amplitude * c.length**2 * exp_moment(c.exponent * c.length) * c.gap
            + c.perturbation * c.length**3 / 3
        ),
    }


def learned_residual(c, query, pred):
    query = np.asarray(query)
    pred = np.asarray(pred)
    if (
        query.shape != (129,)
        or not np.allclose(query, np.linspace(0, c.length, 129), atol=1e-8, rtol=1e-6)
        or pred.shape != (129,)
        or not np.all(np.isfinite(pred))
    ):
        raise ValueError("Complete fixed finite query grid required")
    # Actual learned values only, Simpson quadrature, no exact-label fill.
    moment = float(simpson(query * pred, x=query))
    residual = pred - source(c, query) - c.lam * query * moment
    return float(np.linalg.norm(residual) / max(np.linalg.norm(source(c, query)), 1e-30))
