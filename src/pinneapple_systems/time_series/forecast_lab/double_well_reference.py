"""Synthetic double-well trajectory benchmark; dimensionless mathematical scope."""
from __future__ import annotations

import numpy as np

HORIZONS = (1, 2, 4, 8, 16, 32, 64, 128)
DT = 0.1


def integrate(increments, *, dt=DT, sigma=0.7, a=1.0, b=1.0, x0=1.0):
    """Euler-Maruyama on supplied Brownian increments (not standard normals)."""
    dw = np.asarray(increments, dtype=float)
    if dw.ndim != 2 or not dw.size or not np.isfinite(dw).all():
        raise ValueError("finite nonempty sample-by-substep increments required")
    if not (dt > 0 and a > 0 and b > 0 and sigma >= 0 and np.isfinite([dt, a, b, sigma, x0]).all()):
        raise ValueError("invalid mathematical parameters")
    cur = float(x0)
    h = dt / dw.shape[1]
    out = np.empty(dw.shape[0])
    for i, row in enumerate(dw):
        out[i] = cur
        for delta in row:
            cur += (a * cur - b * cur**3) * h + sigma * delta
            if not np.isfinite(cur):
                raise ValueError("unstable numerical trajectory")
    return out


def exact_deterministic(t, *, a=1.0, b=1.0, x0=0.5):
    """Independent separation-of-variables solution in the zero-noise limit."""
    t = np.asarray(t, dtype=float)
    return x0 / np.sqrt(np.exp(-2 * a * t) + b * x0**2 / a * (1 - np.exp(-2 * a * t)))


def shared_paths(seed, *, n=512, levels=(25, 50, 100, 200, 400), sigma=0.7):
    """Coupled Brownian path study, no independent-noise comparison."""
    fine = max(levels)
    if min(levels) <= 0 or any(fine % j for j in levels):
        raise ValueError("substep counts must divide finest count")
    dw = np.random.default_rng(seed).standard_normal((n, fine)) * np.sqrt(DT / fine)
    return {j: integrate(dw.reshape(n, j, fine // j).sum(axis=2), sigma=sigma) for j in levels}


def generate(n=512, groups=20, seed=10817):
    """Independent paths; observation scale estimated exclusively on training paths."""
    if n <= 160 or groups != 20:
        raise ValueError("campaign requires 20 trajectories and sufficient history")
    ids = np.arange(groups)
    # These fixed disjoint groups precede all data generation.
    split = {"train": ids[:12], "dev": ids[12:16], "locked": ids[16:]}
    roots = np.random.SeedSequence(seed).spawn(groups)
    paths = []
    noise = []
    for root in roots:
        brownian_seed, observation_seed = root.spawn(2)
        dw = np.random.default_rng(brownian_seed).standard_normal((n, 200)) * np.sqrt(DT / 200)
        paths.append(integrate(dw))
        noise.append(np.random.default_rng(observation_seed).standard_normal(n))
    state = np.asarray(paths)
    scale = float(0.1 * state[split["train"]].std())
    obs = state + scale * np.asarray(noise)
    return {"state": state, "obs": obs, "noise_scale": scale, "time": np.arange(n) * DT,
            **split, "seed": seed}


def windows(observations, ids, *, history=32, stride=2):
    """Disjoint trajectory groups; no future elements in each input."""
    rows, target, origins = [], [], []
    for group in ids:
        series = observations[group]
        for t in range(history - 1, len(series) - max(HORIZONS), stride):
            rows.append(series[t - history + 1:t + 1])
            target.append(series[t + np.asarray(HORIZONS)])
            origins.append((group, t))
    return np.asarray(rows), np.asarray(target), np.asarray(origins)


def conformal_radius(pred, truth, *, alpha=0.1):
    """Validation residual quantile by horizon, not a formal independent-window guarantee."""
    scores = np.sort(np.abs(np.asarray(pred) - truth), axis=0)
    k = min(len(scores) - 1, int(np.ceil((len(scores) + 1) * (1 - alpha))) - 1)
    return scores[k]
