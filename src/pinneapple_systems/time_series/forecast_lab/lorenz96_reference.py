"""Dimensionless Lorenz-96 mathematical trajectory reference, not operational."""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

K = 40
F = 8.0
DT = 0.05
HORIZONS = (1, 2, 4, 8, 16, 32, 64)
LAGS = 8
SEED = 11017


def rhs(_t, x):
    """Independent component-index implementation of the original cyclic equation."""
    x = np.asarray(x)
    j = np.arange(x.shape[-1])
    return (x[..., (j + 1) % len(j)] - x[..., (j - 2) % len(j)]) * x[..., (j - 1) % len(j)] - x + F


def integrate(initial, times):
    result = solve_ivp(rhs, (times[0], times[-1]), initial, t_eval=times, method="DOP853",
                       rtol=2e-12, atol=2e-13)
    if not result.success or not np.isfinite(result.y).all():
        raise RuntimeError(result.message)
    return result.y.T


def rk4(initial, n, step):
    state = np.empty((n + 1, K))
    state[0] = initial
    for i in range(n):
        x = state[i]
        a = rhs(0, x)
        b = rhs(0, x + step * a / 2)
        c = rhs(0, x + step * b / 2)
        d = rhs(0, x + step * c)
        state[i + 1] = x + step * (a + 2*b + 2*c + d) / 6
    return state


def study():
    initial = F + np.random.default_rng(11000).normal(size=K)
    times = np.arange(21) * DT
    ref = integrate(initial, times)
    errors = {}
    for sub in (1, 2, 4, 8):
        native = rk4(initial, 20 * sub, DT / sub)[::sub]
        errors[str(sub)] = float(np.linalg.norm(native - ref) / np.linalg.norm(ref))
    balance = np.sum(ref * rhs(0, ref), axis=1) + np.sum(ref**2, axis=1) - F*np.sum(ref, axis=1)
    return {"short_time_relative_l2": errors, "quadratic_identity_max_abs": float(np.abs(balance).max()),
            "equilibrium_error": float(np.max(np.abs(integrate(np.full(K, F), times) - F)))}


def generate(n=512):
    """20 independent initial perturbations; training-only per-channel noise scales."""
    if n <= LAGS + max(HORIZONS):
        raise ValueError("insufficient samples")
    rng = np.random.default_rng(SEED)
    initial = F + 0.01*rng.normal(size=(20, K))
    times = np.arange(n) * DT
    start = np.stack([integrate(x, np.arange(201)*DT)[-1] for x in initial])
    state = np.stack([integrate(x, times) for x in start])
    scale = 0.1 * state[:12].reshape(-1, K).std(axis=0)
    obs = state + rng.normal(size=state.shape) * scale
    return dict(state=state, obs=obs, time=times, initial=initial, start=start, noise_scale=scale,
                train=np.arange(12), dev=np.arange(12, 16), locked=np.arange(16, 20), seed=SEED)


def windows(observations, ids):
    """Causal 8 x 40 history, future observation channel zero (legacy target)."""
    rows, targets, origins = [], [], []
    for group in ids:
        y = observations[group]
        for t in range(LAGS - 1, len(y) - max(HORIZONS), 2):
            rows.append(y[t-LAGS+1:t+1].ravel())
            targets.append(y[t+np.asarray(HORIZONS), 0])
            origins.append((group, t))
    return np.asarray(rows), np.asarray(targets), np.asarray(origins)
