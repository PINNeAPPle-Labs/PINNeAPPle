"""Abstract dimensionless Ornstein-Uhlenbeck reference, no applied interpretation."""
from __future__ import annotations

import numpy as np

DT = 0.1
THETA = 1.0
SIGMA = 1.0
HORIZONS = (1, 2, 4, 8, 16, 32)
SEED = 11217


def transition(dt, theta=THETA, sigma=SIGMA):
    if not np.isfinite([dt, theta, sigma]).all() or dt <= 0 or theta <= 0 or sigma < 0:
        raise ValueError("invalid mathematical transition")
    return np.exp(-theta * dt), sigma**2 * (-np.expm1(-2 * theta * dt)) / (2 * theta)


def exact_path(n, rng):
    phi, q = transition(DT)
    x = np.empty(n)
    x[0] = rng.normal() * SIGMA / np.sqrt(2 * THETA)
    eps = rng.standard_normal(n)
    for i in range(1, n):
        x[i] = phi * x[i-1] + np.sqrt(q) * eps[i]
    return x


def study():
    """Shared Brownian increments with exact correlated OU stochastic integrals."""
    rng = np.random.default_rng(11200)
    n, fine, trials = 32, 128, 256
    h = DT / fine
    dw = rng.normal(size=(n, fine, trials)) * np.sqrt(h)
    phi, q = transition(h)
    cov = SIGMA * (-np.expm1(-THETA*h)) / THETA
    variance = q - cov**2 / h
    innov = cov / h * dw + np.sqrt(max(variance, 0)) * rng.normal(size=dw.shape)
    exact = np.zeros((n+1, trials))
    for i in range(n):
        x = exact[i]
        for k in range(fine):
            x = phi*x + innov[i, k]
        exact[i+1] = x
    errors = {}
    for sub in (1, 2, 4, 8, 16, 32):
        coarse = dw.reshape(n, sub, fine//sub, trials).sum(axis=2)
        x = np.zeros(trials)
        out = [x.copy()]
        for row in coarse:
            for delta in row:
                x = x - THETA*x*DT/sub + SIGMA*delta
            out.append(x.copy())
        errors[str(sub)] = float(np.sqrt(np.mean((np.stack(out)-exact)**2)))
    # Independent one-step sample moment comparison, seeded, not a trajectory score.
    rng = np.random.default_rng(11201)
    m, v = transition(DT)
    samples = m * 0.7 + np.sqrt(v) * rng.normal(size=100000)
    return {"coupled_euler_rmse": errors,
            "moment_mean": float(samples.mean()), "analytic_mean": float(m*.7),
            "moment_variance": float(samples.var()), "analytic_variance": float(v),
            "moment_samples": len(samples)}


def generate(n=512):
    if n <= 64:
        raise ValueError("insufficient samples")
    roots = np.random.SeedSequence(SEED).spawn(20)
    state, noise = [], []
    for root in roots:
        process, obs_seed = root.spawn(2)
        state.append(exact_path(n, np.random.default_rng(process)))
        noise.append(np.random.default_rng(obs_seed).normal(size=n))
    state = np.asarray(state)
    scale = float(0.1 * state[:12].std())
    return dict(state=state, obs=state + scale*np.asarray(noise), time=np.arange(n)*DT,
                noise_scale=scale, train=np.arange(12), dev=np.arange(12,16), locked=np.arange(16,20), seed=SEED)


def windows(observations, ids):
    rows, target, origins = [], [], []
    for group in ids:
        series = observations[group]
        for t in range(31, len(series)-max(HORIZONS), 2):
            rows.append(series[t-31:t+1])
            target.append(series[t+np.asarray(HORIZONS)])
            origins.append((group,t))
    return np.asarray(rows), np.asarray(target), np.asarray(origins)


def conditional_mean(history, observation_std):
    """Known generative law finite-history Gaussian conditional expectation; no locked fitting."""
    history = np.asarray(history, dtype=float)
    if history.ndim != 2 or history.shape[1] != 32 or not np.isfinite(history).all() or observation_std < 0:
        raise ValueError("invalid history or observation scale")
    phi, q = transition(DT)
    mu = np.zeros(len(history))
    var = SIGMA**2/(2*THETA)
    for value in history.T:
        gain = var / (var + observation_std**2)
        mu = mu + gain*(value-mu)
        var = (1-gain)*var
        if value is not None:
            # Advance after every observation; final advance removed by exponent h-1 below.
            mu = phi*mu
            var = phi**2*var+q
    return mu[:,None] * phi**(np.asarray(HORIZONS)-1)
