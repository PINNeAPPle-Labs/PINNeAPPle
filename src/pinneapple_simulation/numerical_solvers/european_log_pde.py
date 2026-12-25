"""Mathematical European Black-Scholes log-coordinate PDE reference.

Independent from the original call-only S-grid FDM. Numerical PDE validation
only; no market data, forecasts, strategy, trading or investment recommendations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded
from scipy.special import ndtr

LIMITATIONS = (
    "Mathematical European call/put PDE with constant volatility, discount and continuous "
    "dividend yield, finite log-price domain, asymptotic finite-endpoint boundaries. "
    "No early exercise, exotic payoffs, stochastic volatility, transaction costs, market "
    "calibration, forecasts, strategy, trading, investment or operational pricing claims. "
    "Greeks are spatial finite differences for tau>0; not derivatives at the nonsmooth payoff."
)


@dataclass(frozen=True)
class EuropeanPDEConfig:
    strike: float = 100.0
    maturity_years: float = 1.0
    half_log_width: float = 2.4
    volatility: float = 0.25
    rate: float = 0.035
    dividend_yield: float = 0.015
    nx: int = 161
    nt: int = 100

    def validate(self):
        if not np.isfinite(
            [
                self.strike,
                self.maturity_years,
                self.half_log_width,
                self.volatility,
                self.rate,
                self.dividend_yield,
            ]
        ).all():
            raise ValueError("finite mathematical parameters required")
        if not (
            1 <= self.strike <= 1000
            and 0.1 <= self.maturity_years <= 3
            and 0.7 <= self.half_log_width <= 4
            and 0.08 <= self.volatility <= 0.7
            and -0.08 <= self.rate <= 0.15
            and 0 <= self.dividend_yield <= 0.12
        ):
            raise ValueError("outside declared constant-coefficient European PDE domain")
        if (
            not isinstance(self.nx, int)
            or not isinstance(self.nt, int)
            or self.nx < 21
            or self.nx % 2 != 1
            or self.nt < 4
        ):
            raise ValueError("odd log grid nx>=21 and nt>=4 required")


def mesh(c):
    c.validate()
    return np.linspace(-c.half_log_width, c.half_log_width, c.nx), np.linspace(
        0, c.maturity_years, c.nt + 1
    )


def analytical(c, x, tau):
    """Closed form price and spatial Greeks (positive remaining time)."""
    x, tau = np.broadcast_arrays(np.asarray(x, float), np.asarray(tau, float))
    if np.any(tau <= 0):
        raise ValueError("Greeks require strictly positive remaining time")
    s = c.strike * np.exp(x)
    a = c.volatility * np.sqrt(tau)
    d1 = (x + (c.rate - c.dividend_yield + 0.5 * c.volatility**2) * tau) / a
    d2 = d1 - a
    discount = np.exp(-c.rate * tau)
    yield_discount = np.exp(-c.dividend_yield * tau)
    call = s * yield_discount * ndtr(d1) - c.strike * discount * ndtr(d2)
    put = c.strike * discount * ndtr(-d2) - s * yield_discount * ndtr(-d1)
    dc = yield_discount * ndtr(d1)
    dp = -yield_discount * ndtr(-d1)
    gamma = yield_discount * np.exp(-0.5 * d1 * d1) / (np.sqrt(2 * np.pi) * s * a)
    return np.stack([call, put, dc, dp, gamma, gamma], axis=-1)


def boundary(c, tau):
    # Far-field asymptotes, not exact analytical boundary values at finite x.
    lo = np.exp(-c.half_log_width - c.dividend_yield * tau) - np.exp(-c.rate * tau)
    hi = np.exp(c.half_log_width - c.dividend_yield * tau) - np.exp(-c.rate * tau)
    return np.array([[max(lo, 0.0), max(hi, 0.0)], [max(-lo, 0.0), max(-hi, 0.0)]])


def coefficients(c, dx):
    diffusion = 0.5 * c.volatility**2 / dx**2
    drift = (c.rate - c.dividend_yield - 0.5 * c.volatility**2) / dx
    if diffusion + 0.5 * drift < 0 or diffusion - 0.5 * drift < 0:
        low = diffusion + max(-drift, 0.0)
        high = diffusion + max(drift, 0.0)
        stencil = "monotone_one_sided"
    else:
        low = diffusion - 0.5 * drift
        high = diffusion + 0.5 * drift
        stencil = "central"
    return low, -low - high - c.rate, high, stencil


def differentiation(c, x, values):
    # Determine Greeks from finite differences only at interior log-grid
    # nodes and positive remaining time; no payoff-kink Greek labels.
    dx = x[1] - x[0]
    v = values[1:, :, :]
    d1 = (v[:, 2:, :] - v[:, :-2, :]) / (2 * dx)
    d2 = (v[:, 2:, :] - 2 * v[:, 1:-1, :] + v[:, :-2, :]) / dx**2
    s = np.exp(x[1:-1])[None, :, None]
    return d1 / s, (d2 - d1) / (c.strike * s * s)


def solve(c):
    x, tau = mesh(c)
    dx = x[1] - x[0]
    dt = tau[1]
    lo, diag, hi, _ = coefficients(c, dx)
    v = np.zeros((len(tau), len(x), 2))
    s = np.exp(x)
    v[0, :, 0] = np.maximum(s - 1.0, 0.0)
    v[0, :, 1] = np.maximum(1.0 - s, 0.0)

    def step(previous, t0, t1, theta):
        delta = t1 - t0
        old = previous[1:-1]
        rhs = (1 + (1 - theta) * delta * diag) * old
        rhs[1:] += (1 - theta) * delta * lo * old[:-1]
        rhs[:-1] += (1 - theta) * delta * hi * old[1:]
        b0, b1 = boundary(c, t0), boundary(c, t1)
        rhs[0] += delta * lo * ((1 - theta) * b0[:, 0] + theta * b1[:, 0])
        rhs[-1] += delta * hi * ((1 - theta) * b0[:, 1] + theta * b1[:, 1])
        ab = np.zeros((3, len(old)))
        ab[0, 1:] = -theta * delta * hi
        ab[1] = 1 - theta * delta * diag
        ab[2, :-1] = -theta * delta * lo
        out = np.empty_like(previous)
        out[0] = b1[:, 0]
        out[-1] = b1[:, 1]
        out[1:-1] = solve_banded((1, 1), ab, rhs)
        return out

    half = step(v[0], 0.0, dt / 2, 1.0)
    v[1] = step(half, dt / 2, dt, 1.0)
    for j in range(2, len(tau)):
        v[j] = step(v[j - 1], tau[j - 1], tau[j], 0.5)
    delta, gamma = differentiation(c, x, v)
    return {
        "log_moneyness": x,
        "tau_years": tau,
        "normalized_price": v,
        "rannacher_half_normalized": half,
        "delta": delta,
        "gamma": gamma,
    }


def audit(c, r):
    x, t = mesh(c)
    if not np.array_equal(r["log_moneyness"], x) or not np.array_equal(r["tau_years"], t):
        raise ValueError("mathematical grid archive mismatch")
    v = np.asarray(r["normalized_price"])
    half = np.asarray(r["rannacher_half_normalized"])
    if (
        v.shape != (len(t), len(x), 2)
        or half.shape != (len(x), 2)
        or not np.isfinite(v).all()
        or not np.isfinite(half).all()
    ):
        raise ValueError("invalid PDE archive fields")
    d, g = differentiation(c, x, v)
    if not np.array_equal(d, r["delta"]) or not np.array_equal(g, r["gamma"]):
        raise ValueError("Greeks finite-difference replay mismatch")
    s = np.exp(x)
    initial = np.column_stack([np.maximum(s - 1, 0), np.maximum(1 - s, 0)])
    dx = x[1] - x[0]
    lo, diag, hi, scheme = coefficients(c, dx)

    def apply(a):
        return lo * a[:-2] + diag * a[1:-1] + hi * a[2:]

    def residual(a, b, t0, t1, theta):
        return float(
            np.max(
                abs((b[1:-1] - a[1:-1]) - (t1 - t0) * ((1 - theta) * apply(a) + theta * apply(b)))
            )
        )

    dt = t[1]
    resid = [residual(v[0], half, 0.0, dt / 2, 1.0), residual(half, v[1], dt / 2, dt, 1.0)]
    resid.extend(residual(v[j - 1], v[j], t[j - 1], t[j], 0.5) for j in range(2, len(t)))
    bound = max(float(np.max(abs(v[j, [0, -1], :] - boundary(c, tt).T))) for j, tt in enumerate(t))
    bound = max(bound, float(np.max(abs(half[[0, -1]] - boundary(c, dt / 2).T))))
    asset = s[None, :] * np.exp(-c.dividend_yield * t[:, None])
    discount = np.exp(-c.rate * t[:, None])
    parity = asset - discount
    lower = np.stack([np.maximum(parity, 0.0), np.maximum(-parity, 0.0)], axis=-1)
    upper = np.stack([asset, np.broadcast_to(discount, asset.shape)], axis=-1)
    # Price bounds, parity and monotonicity have explicit numerical tolerances
    # acknowledging finite differences and finite endpoint truncation.
    xx, tt = np.meshgrid(x[1:-1], t[1:])
    exact = analytical(c, xx, tt)
    native = np.concatenate([c.strike * v[1:, 1:-1, :], d, g], axis=-1)
    valid = (abs(xx) <= 0.65) & (tt >= 0.12 * c.maturity_years)
    e = (native - exact)[valid]
    ref = exact[valid]
    rel = np.linalg.norm(e, axis=0) / np.maximum(np.linalg.norm(ref, axis=0), 1e-30)
    metrics = {
        "startup_and_cn_residual": float(max(resid)),
        "payoff_error": float(np.max(abs(v[0] - initial))),
        "boundary_error": bound,
        "negative_price": float(max(0.0, -v.min())),
        "price_bound_violation": float(max(0.0, np.max(lower - v), np.max(v - upper))),
        "parity_max_normalized": float(np.max(abs(v[:, :, 0] - v[:, :, 1] - parity))),
        "call_monotonic_violation": float(max(0.0, -np.diff(v[:, :, 0], axis=1).min())),
        "put_monotonic_violation": float(max(0.0, np.diff(v[:, :, 1], axis=1).max())),
        "central_price_relative_l2": float(
            np.linalg.norm(e[:, :2]) / max(np.linalg.norm(ref[:, :2]), 1e-30)
        ),
        "central_delta_relative_l2": float(
            np.linalg.norm(e[:, 2:4]) / max(np.linalg.norm(ref[:, 2:4]), 1e-30)
        ),
        "central_gamma_relative_l2": float(
            np.linalg.norm(e[:, 4:]) / max(np.linalg.norm(ref[:, 4:]), 1e-30)
        ),
        "central_per_field_relative_l2": rel.tolist(),
        "stencil": scheme,
    }
    if (
        max(metrics[k] for k in ("startup_and_cn_residual", "payoff_error", "boundary_error"))
        > 1e-8
    ):
        raise ValueError("native discrete PDE recurrence or boundary mismatch")
    if (
        metrics["negative_price"] > 1e-7
        or max(
            metrics[k]
            for k in (
                "price_bound_violation",
                "parity_max_normalized",
                "call_monotonic_violation",
                "put_monotonic_violation",
            )
        )
        > 0.003
    ):
        raise ValueError("native finite-domain mathematical price screen failed")
    return metrics
