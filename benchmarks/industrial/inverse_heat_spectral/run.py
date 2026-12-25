"""Independent benign scalar plate inverse benchmark, original ID/OOD preserved."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

from pinneapple_analysis.benchmark.builtin import inverse_heat_impl as legacy
from pinneapple_simulation.numerical_solvers.heat_fv_reference import (
    interp_grid,
    plate_2d,
)
from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult

SEED = 20817
LX, LY = legacy.FV["lx"], legacy.FV["ly"]
KT = legacy.FV["k"] * legacy.FV["t"]
AIR = legacy.FV["t_air"]
SENS = legacy.SENS
HELD = np.array([[0.02, 0.02], [0.04, 0.04], [0.06, 0.02], [0.08, 0.04]])
NOISE = legacy.NOISE


def coefficients(axis_length, center, half, width, n):
    """Independent continuous quadrature of separated smooth source moments."""
    x, w = leggauss(80)
    parts = np.unique(
        np.clip([0, center - half, center, center + half, axis_length], 0, axis_length)
    )
    nodes = np.concatenate(
        [(a + b) / 2 + (b - a) * x / 2 for a, b in itertools.pairwise(parts)]
    )
    weights = np.concatenate([(b - a) * w / 2 for a, b in itertools.pairwise(parts)])
    source = 0.5 * (1 + np.tanh((half - abs(nodes - center)) / width))
    cos = np.cos(np.pi * np.outer(np.arange(n), nodes / axis_length))
    moments = cos @ (weights * source)
    return moments / moments[0] * np.r_[1, np.full(n - 1, 2.0)] / axis_length


def spectral_setup(n):
    xc, yc, half, width = legacy.FV["device"]
    cx = coefficients(LX, xc, half, width, n)
    cy = coefficients(LY, yc, half, width, n)
    lam = (
        KT
        * np.pi**2
        * ((np.arange(n)[None, :] / LX) ** 2 + (np.arange(n)[:, None] / LY) ** 2)
    )
    return np.outer(cy, cx), lam


def sensor_table(h, n, points=SENS):
    q, lam = spectral_setup(n)
    mode = np.arange(n)
    basis = np.array(
        [
            np.outer(
                np.cos(mode * np.pi * y / LY), np.cos(mode * np.pi * x / LX)
            ).ravel()
            for x, y in points
        ]
    )
    return (
        q.ravel()[None, :] / (lam.ravel()[None, :] + 2 * np.atleast_1d(h)[:, None])
    ) @ basis.T


def field(h, power, x, y, n=128):
    q, lam = spectral_setup(n)
    mode = np.arange(n)
    return AIR + power * np.cos(np.pi * np.outer(y / LY, mode)) @ (
        q / (lam + 2 * h)
    ) @ np.cos(np.pi * np.outer(mode, x / LX))


def posterior(grid, table, power, readings, bounded=False):
    """Predeclared log-uniform prior on the specified range, actual grid posterior."""
    pred = AIR + power * table
    logp = -0.5 * np.sum(((pred - readings) / NOISE) ** 2, axis=1)
    if bounded:
        logp[(grid < legacy.H_RANGE[0]) | (grid > legacy.H_RANGE[1])] = -np.inf
    probability = np.exp(logp - np.max(logp))
    probability /= probability.sum()
    cdf = np.cumsum(probability)
    med, lo, hi = np.interp([0.5, 0.05, 0.95], cdf, grid)
    return float(med), float(lo), float(hi), probability


def study():
    p, h = 10.0, 25.0
    ref = sensor_table([h], 192)[0] * p + AIR
    modes = [
        {
            "n": n,
            "sensor_rmse": float(
                np.sqrt(np.mean((sensor_table([h], n)[0] * p + AIR - ref) ** 2))
            ),
        }
        for n in (24, 48, 96, 128)
    ]
    fv = []
    for nx, ny in ((50, 30), (100, 60), (200, 120)):
        x, y, t = plate_2d(h, nx=nx, ny=ny, power=p, **legacy.FV)
        obs = interp_grid(x, y, t, SENS[:, 0], SENS[:, 1])
        fv.append(
            {
                "nx": nx,
                "ny": ny,
                "sensor_rmse": float(np.sqrt(np.mean((obs - ref) ** 2))),
            }
        )
    # Independent analytic uniform-source limit; zero Fourier mode balance.
    q, _ = spectral_setup(96)
    return {
        "mode_refinement": modes,
        "legacy_fv_refinement": fv,
        "normalized_constant_source": float(q[0, 0] * LX * LY),
        "global_energy_zero_mode_relative": float(
            abs(2 * h * (p * q[0, 0] / (2 * h)) * LX * LY / p - 1)
        ),
    }


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "dataset.npz").exists():
        raise FileExistsError("refuse overwrite")
    rng = np.random.default_rng(SEED)
    samples = np.column_stack(
        [
            rng.uniform(*legacy.P_RANGE, 16),
            np.exp(
                rng.uniform(np.log(legacy.H_RANGE[0]), np.log(legacy.H_RANGE[1]), 16)
            ),
        ]
    )
    fixed = np.asarray(
        [row for group in ("id", "ood") for row in legacy.CASES[group]], float
    )
    grid = np.geomspace(1, 300, 801)
    table = sensor_table(grid, 96)
    held_table = sensor_table(grid, 96, HELD)
    truth_train = sensor_table(samples[:, 1], 192) * samples[:, 0, None] + AIR
    noise_train = rng.normal(0, NOISE, truth_train.shape)
    obs_train = truth_train + noise_train
    baseline = float(np.median(samples[:12, 1]))
    # Frozen dev-only inflation of central posterior intervals; four groups, no formal coverage.
    dev = []
    predictive_dev = []
    for (power, h), obs in zip(samples[12:], obs_train[12:], strict=True):
        med, lo, hi, prob = posterior(grid, table, power, obs)
        width = max(med - lo, hi - med, 1e-8)
        dev.append(abs(h - med) / width)
        ph = AIR + power * held_table
        mean = prob @ ph
        std = np.sqrt(prob @ ((ph - mean) ** 2))
        ref = AIR + power * sensor_table([h], 192, HELD)[0]
        predictive_dev.append(float(np.max(abs(mean - ref) / np.maximum(std, 1e-8))))
    inflate = max(1.0, max(dev))
    pred_inflate = max(1.645, max(predictive_dev))
    high_truth = sensor_table(fixed[:, 1], 192) * fixed[:, 0, None] + AIR
    legacy_truth = []
    for power, h in fixed:
        x, y, t = legacy.fv_field(h, power)
        legacy_truth.append(interp_grid(x, y, t, SENS[:, 0], SENS[:, 1]))
    legacy_truth = np.asarray(legacy_truth)
    # Exactly reuse legacy seed+100 noise convention for each fixed case, four repeats.
    noises = np.stack(
        [np.random.default_rng(i + 100).normal(0, NOISE, len(SENS)) for i in range(4)]
    )
    readings = np.stack(
        [
            legacy_truth[:, None, :] + noises[None, :, :],
            high_truth[:, None, :] + noises[None, :, :],
        ]
    )
    results = []
    posterior_mass = []
    x = (np.arange(100) + 0.5) * LX / 100
    y = (np.arange(60) + 0.5) * LY / 60
    native_fields = np.stack([field(h, p, x, y, 192) for p, h in fixed])
    predictions = []
    for source, observations in zip(
        ("legacy_fv_readings", "independent_spectral_readings"), readings, strict=True
    ):
        for i, (power, h) in enumerate(fixed):
            for seed, obs in enumerate(observations[i]):
                for mode, bounded in (("bounded", True), ("broad", False)):
                    med, lo, hi, prob = posterior(grid, table, power, obs, bounded)
                    width = max(med - lo, hi - med) * inflate
                    low = max(legacy.H_RANGE[0] if bounded else 1, med - width)
                    high = min(legacy.H_RANGE[1] if bounded else 300, med + width)
                    ph = AIR + power * held_table
                    ph_mean = prob @ ph
                    ph_std = np.sqrt(prob @ ((ph - ph_mean) ** 2))
                    ph_truth = AIR + power * sensor_table([h], 192, HELD)[0]
                    pred = field(med, power, x, y, 96)
                    posterior_mass.append(prob)
                    predictions.append(pred)
                    results.append(
                        {
                            "source": source,
                            "kind": "id" if i < 3 else "ood",
                            "case": i,
                            "seed": seed,
                            "mode": mode,
                            "true_h": float(h),
                            "estimated_h": med,
                            "relative_error": abs(med - h) / h,
                            "prior_median_error": abs(baseline - h) / h,
                            "covered": bool(low <= h <= high),
                            "heldout_prediction_rmse": float(
                                np.sqrt(np.mean((ph_mean - ph_truth) ** 2))
                            ),
                            "heldout_pred_covered": float(
                                np.mean(
                                    abs(ph_mean - ph_truth) <= pred_inflate * ph_std
                                )
                            ),
                            "inflated_interval": [
                                float(low),
                                float(high),
                            ],
                            "sensor_rmse": float(
                                np.sqrt(
                                    np.mean(
                                        (AIR + power * sensor_table([med], 96)[0] - obs)
                                        ** 2
                                    )
                                )
                            ),
                            "field_rmse": float(
                                np.sqrt(np.mean((pred - native_fields[i]) ** 2))
                            ),
                        }
                    )
    np.savez_compressed(
        out / "dataset.npz",
        training_parameters=samples[:12],
        dev_parameters=samples[12:],
        train_dev_noisy=obs_train,
        train_dev_truth=truth_train,
        fixed_parameters=fixed,
        sensors=SENS,
        heldout_positions=HELD,
        noises=noises,
        legacy_truth=legacy_truth,
        spectral_truth=high_truth,
        readings=readings,
        x=x,
        y=y,
        native_fields=native_fields,
    )
    np.savez_compressed(
        out / "posterior.npz",
        grid=grid,
        masses=np.stack(posterior_mass),
        predicted_fields=np.stack(predictions),
    )
    stats = {}
    for source in ("legacy_fv_readings", "independent_spectral_readings"):
        for kind in ("id", "ood"):
            for mode in ("bounded", "broad"):
                rows = [
                    r
                    for r in results
                    if (r["source"], r["kind"], r["mode"]) == (source, kind, mode)
                ]
                stats[f"{source}_{kind}_{mode}"] = {
                    k: float(np.mean([r[k] for r in rows]))
                    for k in (
                        "relative_error",
                        "prior_median_error",
                        "covered",
                        "field_rmse",
                        "sensor_rmse",
                        "heldout_prediction_rmse",
                        "heldout_pred_covered",
                    )
                }
    checks = study()
    gates = [
        SurrogateGateResult(
            "source_normalization", checks["global_energy_zero_mode_relative"] < 1e-12
        ).to_dict(),
        SurrogateGateResult(
            "spectral_refinement",
            checks["mode_refinement"][-1]["sensor_rmse"]
            < checks["mode_refinement"][0]["sensor_rmse"],
        ).to_dict(),
        SurrogateGateResult(
            "id_broad_beats_train_prior",
            stats["independent_spectral_readings_id_broad"]["relative_error"]
            < stats["independent_spectral_readings_id_broad"]["prior_median_error"],
        ).to_dict(),
        SurrogateGateResult(
            "bounded_ood_coverage",
            stats["independent_spectral_readings_ood_bounded"]["covered"] >= 0.85,
        ).to_dict(),
        SurrogateGateResult(
            "broad_ood_coverage",
            stats["independent_spectral_readings_ood_broad"]["covered"] >= 0.85,
        ).to_dict(),
        SurrogateGateResult(
            "experimental_validation",
            None,
            detail="Synthetic scalar mathematical benchmark",
        ).to_dict(),
    ]
    report = {
        "legacy_cases": legacy.CASES,
        "prior_median": baseline,
        "dev_inflation": inflate,
        "dev_predictive_inflation": pred_inflate,
        "stats": stats,
        "results": results,
        "study": checks,
        "gates": gates,
        "decision": "REJECT" if any(g["passed"] is False for g in gates) else "REVIEW",
        "hashes": {
            k: hashlib.sha256((out / k).read_bytes()).hexdigest()
            for k in ("dataset.npz", "posterior.npz")
        },
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for mode, ax in zip(("bounded", "broad"), axes, strict=True):
        rr = [
            r
            for r in results
            if r["source"] == "independent_spectral_readings" and r["mode"] == mode
        ]
        for kind in ("id", "ood"):
            sel = [r for r in rr if r["kind"] == kind]
            ax.scatter(
                [r["true_h"] for r in sel], [r["estimated_h"] for r in sel], label=kind
            )
        ax.plot([0, 220], [0, 220], "k:")
        ax.set(title=f"{mode} prior", xlabel="True h", ylabel="Inferred h")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "inverse.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    run(p.parse_args().out)
