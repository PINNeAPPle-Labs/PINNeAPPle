"""Independent low-temperature civilian bench cooling identifiability experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.special import logsumexp

from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult

AREA = 0.012
SIGMA = 0.3
SEED = 12117
GROUPS = {
    "train": tuple(range(12)),
    "dev": tuple(range(12, 16)),
    "locked": tuple(range(16, 20)),
}
EARLY = np.linspace(0.0, 1800.0, 31)
FUTURE = np.linspace(1900.0, 3650.0, 8)
DRAWS = 2048
# Fixed broad log-rate grid in s^-1, chosen before data generation.
LOG_RATE = np.linspace(np.log(5e-5), np.log(0.002), 401)


def forward(rate, t0, air, t):
    return air + (t0 - air) * np.exp(-rate * np.asarray(t))


def numerical(rate, t0, air, t):
    sol = solve_ivp(
        lambda _t, y: -rate * (y - air),
        (0, float(max(t))),
        [t0],
        t_eval=t,
        rtol=1e-11,
        atol=1e-12,
        method="DOP853",
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y[0]


def study():
    h, c, t0, air = 11.0, 450.0, 60.0, 23.0
    rate = h * AREA / c
    t = np.linspace(0.0, 3650.0, 100)
    ref = forward(rate, t0, air, t)
    numerical_error = float(np.max(np.abs(numerical(rate, t0, air, t) - ref)))
    energy = c * (t0 - ref[-1])
    errors = []
    for n in (32, 64, 128, 256):
        grid = np.linspace(0.0, 3650.0, n + 1)
        flux = h * AREA * (forward(rate, t0, air, grid) - air)
        removed = np.trapezoid(flux, grid)
        errors.append(float(abs(removed - energy) / energy))
    return {
        "analytic_vs_dop853_max_C": numerical_error,
        "energy_relative_error_trapezoid": errors,
        "energy_grid_intervals": [32, 64, 128, 256],
        "energy_removed_J": float(energy),
    }


def generate(out):
    rng = np.random.default_rng(SEED)
    # Civil laboratory temperature range, illustrative material and sensor parameters.
    theta = rng.uniform(
        [7.0, 250.0, 45.0, 20.0], [15.0, 450.0, 75.0, 25.0], size=(20, 4)
    )
    time = np.r_[EARLY, FUTURE]
    truth = np.stack([forward(h * AREA / c, t0, air, time) for h, c, t0, air in theta])
    observed = truth + SIGMA * rng.normal(size=truth.shape)
    np.savez_compressed(
        out / "source.npz",
        theta=theta,
        time=time,
        truth=truth,
        observed=observed,
        area=AREA,
        sensor_std=SIGMA,
    )


def train_prior(theta):
    h, c, t0, air = theta[list(GROUPS["train"])].T
    q = np.c_[np.log(h * AREA / c), t0, air, np.log(c)]
    center = q.mean(axis=0)
    # Deliberate broadening avoids overstating confidence from twelve synthetic labels.
    scale = np.maximum(2 * q.std(axis=0, ddof=1), [0.3, 5.0, 2.0, 0.25])
    return center, scale


def posterior(observed, center, scale, seed):
    """Grid marginalization of rate, conditional Gaussian for T0/air, prior-only C."""
    rng = np.random.default_rng(seed)
    p0 = np.diag(1 / scale[1:3] ** 2)
    m0 = center[1:3]
    means, covs, log_weight = [], [], []
    for lr in LOG_RATE:
        e = np.exp(-np.exp(lr) * EARLY)
        x = np.c_[e, 1 - e]
        p = p0 + x.T @ x / SIGMA**2
        cov = np.linalg.inv(p)
        mean = cov @ (p0 @ m0 + x.T @ observed / SIGMA**2)
        # Integrated Gaussian likelihood under a Gaussian prior on linear coefficients.
        lw = (
            0.5 * mean @ p @ mean
            - 0.5 * np.linalg.slogdet(p)[1]
            - 0.5 * ((lr - center[0]) / scale[0]) ** 2
        )
        means.append(mean)
        covs.append(cov)
        log_weight.append(lw)
    weights = np.exp(np.asarray(log_weight) - logsumexp(log_weight))
    idx = rng.choice(len(LOG_RATE), size=DRAWS, p=weights)
    mean = np.asarray(means)[idx]
    chol = np.linalg.cholesky(np.asarray(covs)[idx])
    coeff = mean + np.einsum("nij,nj->ni", chol, rng.normal(size=(DRAWS, 2)))
    rate = np.exp(LOG_RATE[idx])
    # The temperature likelihood is exactly independent of C after reparameterization.
    c = np.exp(rng.normal(center[3], scale[3], DRAWS))
    h = rate * c / AREA
    forecast = coeff[:, 1, None] + (coeff[:, 0, None] - coeff[:, 1, None]) * np.exp(
        -rate[:, None] * FUTURE
    )
    noisy = forecast + SIGMA * rng.normal(size=forecast.shape)
    return {
        "weights": weights,
        "rate": rate,
        "coeff": coeff,
        "C": c,
        "h": h,
        "forecast": forecast,
        "noisy": noisy,
    }


def ls(observed):
    def fun(q):
        return (forward(np.exp(q[0]), q[1], q[2], EARLY) - observed) / SIGMA

    x = least_squares(
        fun,
        [np.log(0.00035), observed[0], 22.5],
        bounds=([LOG_RATE[0], 30.0, 10.0], [LOG_RATE[-1], 90.0, 40.0]),
    )
    if not x.success:
        raise RuntimeError("calibration failed")
    return np.r_[np.exp(x.x[0]), x.x[1:]]


def jacobian(h, c, t0, air):
    rate = h * AREA / c
    e = np.exp(-rate * EARLY)
    # Derivatives w.r.t log(h), log(C), T0, air; the first two columns are negatives.
    v = -(t0 - air) * rate * EARLY * e
    return np.c_[v, -v, e, 1 - e]


def gate(name, value, tolerance):
    return SurrogateGateResult(
        name, bool(value <= tolerance), float(value), float(tolerance)
    ).to_dict()


def fit(out):
    with np.load(out / "source.npz", allow_pickle=False) as d:
        theta, observed, truth = d["theta"], d["observed"], d["truth"]
    center, scale = train_prior(theta)
    all_post = []
    lsf = []
    singular = []
    for i, q in enumerate(theta):
        post = posterior(observed[i, : len(EARLY)], center, scale, SEED + 1 + i)
        all_post.append(post)
        lsf.append(ls(observed[i, : len(EARLY)]))
        singular.append(np.linalg.svd(jacobian(*q), compute_uv=False))
    rate = np.stack([p["rate"] for p in all_post])
    coeff = np.stack([p["coeff"] for p in all_post])
    cap = np.stack([p["C"] for p in all_post])
    h_unknown = np.stack([p["h"] for p in all_post])
    h_known = rate * theta[:, 1, None] / AREA
    predict = np.stack([p["forecast"] for p in all_post])
    noisy = np.stack([p["noisy"] for p in all_post])
    weights = np.stack([p["weights"] for p in all_post])
    lsf = np.asarray(lsf)
    baseline = np.stack([forward(*q, FUTURE) for q in lsf])
    center_pred = predict.mean(axis=1)
    # Posterior predictive intervals then validation-only symmetric inflation.
    lower, upper = np.quantile(noisy, [0.05, 0.95], axis=1)
    width = np.maximum(center_pred - lower, upper - center_pred)
    future_obs = observed[:, len(EARLY) :]
    future_truth = truth[:, len(EARLY) :]
    dev = np.asarray(GROUPS["dev"])
    locked = np.asarray(GROUPS["locked"])
    factor = max(
        1.0,
        float(
            np.quantile(
                np.abs(future_obs[dev] - center_pred[dev]) / width[dev],
                0.9,
                method="higher",
            )
        ),
    )
    calibrated_width = width * factor

    def interval(x):
        return np.quantile(x, [0.05, 0.5, 0.95], axis=1).T

    intervals = {
        k: interval(x)
        for k, x in (
            ("rate", rate),
            ("h_known_C", h_known),
            ("h_unknown_C", h_unknown),
            ("C_unknown", cap),
        )
    }
    # Independent rank check and prior-sensitivity demonstration: doubling C prior location
    # doubles inferred h at identical rate/temperature curve.
    rank_ratios = np.asarray(singular)[:, -1] / np.asarray(singular)[:, 0]
    gates = [
        gate("native_analytic_agreement", study()["analytic_vs_dop853_max_C"], 1e-7),
        gate("structural_null_singular_ratio", rank_ratios.max(), 1e-12),
    ]
    metrics = {}
    for i in locked:
        err = center_pred[i] - future_truth[i]
        rmse = float(np.sqrt(np.mean(err**2)))
        base = float(np.sqrt(np.mean((baseline[i] - future_truth[i]) ** 2)))
        true_rate = theta[i, 0] * AREA / theta[i, 1]
        rate_rel = abs(intervals["rate"][i, 1] - true_rate) / true_rate
        coverage = float(
            np.mean(np.abs(future_obs[i] - center_pred[i]) <= calibrated_width[i])
        )
        metrics[str(i)] = {
            "future_latent_rmse_C": rmse,
            "ls_future_latent_rmse_C": base,
            "rate_relative_error": float(rate_rel),
            "future_noisy_coverage": coverage,
            "h_known_C_90": intervals["h_known_C"][i].tolist(),
            "h_unknown_C_90": intervals["h_unknown_C"][i].tolist(),
            "C_unknown_90": intervals["C_unknown"][i].tolist(),
            "rate_90": intervals["rate"][i].tolist(),
            "true_h": float(theta[i, 0]),
            "true_C": float(theta[i, 1]),
            "true_rate": float(true_rate),
        }
        gates += [
            gate(f"case{i}:future_rmse_C", rmse, 1.0),
            gate(f"case{i}:rate_relative_error", rate_rel, 0.15),
        ]
    cov = float(
        np.mean(
            np.abs(future_obs[locked] - center_pred[locked]) <= calibrated_width[locked]
        )
    )
    gates.append(gate("locked_noisy_coverage_shortfall", max(0.0, 0.9 - cov), 0.15))
    gates.append(
        SurrogateGateResult(
            "identify_h_and_C_individually",
            False,
            detail="Exact h/C likelihood ridge; intervals depend on capacity prior, not identification.",
        ).to_dict()
    )
    gates.append(
        SurrogateGateResult(
            "physical_validation",
            None,
            detail="Synthetic low-temperature Newton cooling; no laboratory measurements.",
        ).to_dict()
    )
    np.savez_compressed(
        out / "posterior.npz",
        rate_grid=LOG_RATE,
        weights=weights,
        rate=rate,
        coeff=coeff,
        C=cap,
        h_unknown=h_unknown,
        h_known=h_known,
        forecast=predict,
        center_pred=center_pred,
        calibrated_width=calibrated_width,
        baseline=baseline,
        prior_center=center,
        prior_scale=scale,
        svd=singular,
    )
    r = {
        "case": "cooling_ratio_identifiability",
        "groups": GROUPS,
        "seed": SEED,
        "area_m2": AREA,
        "sensor_std_C": SIGMA,
        "draws_per_case": DRAWS,
        "rate_grid_points": len(LOG_RATE),
        "prior_center": center.tolist(),
        "prior_scale": scale.tolist(),
        "native_study": study(),
        "max_null_singular_ratio": float(rank_ratios.max()),
        "prior_sensitivity": "multiplying C by 2 multiplies h by 2 at identical rate and likelihood",
        "dev_calibration_factor": factor,
        "locked_noisy_coverage": cov,
        "locked_metrics": metrics,
        "gates": gates,
        "status": "REJECT" if any(g["passed"] is False for g in gates) else "REVIEW",
        "identifiability": "only rate and linear temperature parameters informed by cooling curve; known C resolves h",
    }
    (out / "report.json").write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    print(r["status"], r["locked_noisy_coverage"], r["max_null_singular_ratio"])


def plot(out):
    import matplotlib.pyplot as plt

    with (
        np.load(out / "source.npz", allow_pickle=False) as d,
        np.load(out / "posterior.npz", allow_pickle=False) as p,
    ):
        i = 16
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
        ax[0].plot(d["time"], d["truth"][i], label="Synthetic truth")
        ax[0].scatter(EARLY, d["observed"][i, : len(EARLY)], s=8, label="Calibration")
        ax[0].scatter(
            FUTURE, d["observed"][i, len(EARLY) :], s=8, label="Held-out observations"
        )
        ax[0].plot(FUTURE, p["center_pred"][i], label="Posterior mean")
        ax[0].fill_between(
            FUTURE,
            p["center_pred"][i] - p["calibrated_width"][i],
            p["center_pred"][i] + p["calibrated_width"][i],
            alpha=0.2,
        )
        ax[0].set(
            title="Locked bench case", xlabel="Time (s)", ylabel="Temperature (°C)"
        )
        ax[0].legend(fontsize=6)
        ax[1].scatter(p["C"][i], p["h_unknown"][i], s=4, alpha=0.3)
        ax[1].set(
            title="Capacity/convection ambiguity", xlabel="C (J/K)", ylabel="h (W/m²K)"
        )
        ax[2].hist(
            p["h_unknown"][i], bins=30, alpha=0.5, density=True, label="Unknown C"
        )
        ax[2].hist(p["h_known"][i], bins=30, alpha=0.5, density=True, label="Known C")
        ax[2].set(title="Prior-dependent h inference", xlabel="h (W/m²K)")
        ax[2].legend(fontsize=7)
        fig.savefig(out / "cooling.png", dpi=150)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--generate-only", action="store_true")
    mode.add_argument("--fit-existing", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    raw = a.out / "source.npz"
    if not a.fit_existing:
        if raw.exists():
            raise FileExistsError("refuse overwrite frozen synthetic data")
        generate(a.out)
        (a.out / "source.sha256").write_text(
            hashlib.sha256(raw.read_bytes()).hexdigest()
        )
    if a.generate_only:
        return
    if (
        hashlib.sha256(raw.read_bytes()).hexdigest()
        != (a.out / "source.sha256").read_text()
    ):
        raise ValueError("frozen synthetic source hash mismatch")
    if (a.out / "posterior.npz").exists():
        raise FileExistsError("refuse overwrite posterior")
    fit(a.out)
    plot(a.out)
    (a.out / "sha256.json").write_text(
        json.dumps(
            {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(a.out.iterdir())
                if p.is_file() and p.name != "sha256.json"
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
