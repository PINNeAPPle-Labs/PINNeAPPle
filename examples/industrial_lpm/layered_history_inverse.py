"""Cross-grid layered reservoir inverse demonstration, early-only fit."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.oilfield.history_match import split_observations
from pinneapple_simulation.oilfield.layered_history_match import (
    BOUNDS,
    CHANNELS,
    TRUTH,
    LayeredHistoryConfig,
    evaluate_layered,
    fit_layered,
    observation_values,
    simulate_layered,
    synthetic_observations,
)

from .layered_history_match import audit_reference, write_native


def run_inverse(out, starts=2, max_nfev=18, seed=17):
    from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult

    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=False)
    fitc = LayeredHistoryConfig()
    truthc = replace(fitc, nx=16, ny=10, nz=6, max_step_days=0.125, truth_perturbation=0.06)
    truth = simulate_layered(truthc, TRUTH, record_steps=True)
    obs = synthetic_observations(truth, seed)
    cal, locked = split_observations(obs, fitc.calibration_reports)
    # Save truth and observation split before optimization; no future values
    # passed to fit. Known finer truth and explicit structural mismatch.
    _, q, y = write_native(truth, folder / "truth")
    truth_balance = audit_reference(folder / "truth/native_fields.npz", truthc, TRUTH, q, y)
    np.savez_compressed(
        folder / "observations.npz",
        channels=np.array(CHANNELS),
        sigma=obs.sigma,
        calibration_indices=cal.report_indices,
        calibration_values=cal.values,
        locked_indices=locked.report_indices,
        locked_values=locked.values,
        truth=observation_values(truth)[1:],
    )
    fit = fit_layered(fitc, cal, starts=starts, max_nfev=max_nfev)
    (folder / "fit_early_only.json").write_text(json.dumps(fit, indent=2, allow_nan=False))
    fitted, baseline, metrics = evaluate_layered(fitc, fit["log_estimate"], cal, locked)
    closures = {"truth": truth_balance}
    for name, r in (("fitted", fitted), ("baseline", baseline)):
        _, q, y = write_native(r, folder / name)
        closures[name] = audit_reference(
            folder / name / "native_fields.npz", r.config, r.log_params, q, y
        )
    # Bounded local covariance sensitivity samples, not a posterior or prediction
    # interval. Fixed seed and budget, no selection against locked observations.
    sample_params = []
    sample_predictions = []
    if fit["local_log_covariance"] is not None:
        rng = np.random.default_rng(2048)
        for _ in range(128):
            x = rng.multivariate_normal(fit["log_estimate"], fit["local_log_covariance"])
            if np.any(x < BOUNDS[0]) or np.any(x > BOUNDS[1]):
                continue
            sample_params.append(x)
            sample_predictions.append(observation_values(simulate_layered(fitc, x))[1:])
            if len(sample_params) >= 8:
                break
    f, b, tr = (
        observation_values(fitted)[1:],
        observation_values(baseline)[1:],
        observation_values(truth)[1:],
    )
    np.savez_compressed(
        folder / "predictions.npz",
        fitted=f,
        baseline=b,
        truth=tr,
        bounded_local_log_samples=np.asarray(sample_params).reshape(-1, 3),
        bounded_local_prediction_samples=np.asarray(sample_predictions).reshape(
            -1, fitc.reports, len(CHANNELS)
        ),
    )
    checks = [
        SurrogateGateResult(
            f"native.{name}.local_pressure_phase_balance",
            v <= 1e-8,
            v,
            1e-8,
            "Independent raw local pressure and phase recurrence",
        ).to_dict()
        for name, v in closures.items()
    ]
    checks.extend(
        [
            SurrogateGateResult(
                "history_match.locked_rmse",
                metrics["heldout_rmse"] <= 2.0,
                metrics["heldout_rmse"],
                2.0,
                "Predeclared heldout threshold in observation sigma units",
            ).to_dict(),
            SurrogateGateResult(
                "history_match.locked_baseline",
                metrics["heldout_rmse"] < metrics["baseline_heldout_rmse"],
                metrics["heldout_rmse"],
                metrics["baseline_heldout_rmse"],
                "Frozen estimate vs nominal",
            ).to_dict(),
            SurrogateGateResult(
                "history_match.identifiability",
                fit["jacobian_rank"] == 3 and fit["jacobian_condition"] <= 1e4,
                fit["jacobian_condition"],
                1e4,
                "Local full Jacobian rank and condition, not global uniqueness",
            ).to_dict(),
        ]
    )
    forecast_checks = checks[:5]
    bound_count = sum(fit["active_parameter_bounds"])
    checks.append(
        SurrogateGateResult(
            "history_match.parameter_bound_limited",
            bound_count == 0,
            bound_count,
            0.0,
            "Post-fit recovery diagnostic: active parameter bounds invalidate unconstrained parameter-identifiability claims; no change to frozen fit.",
        ).to_dict()
    )
    summary = {
        "truth_configuration": asdict(truthc),
        "fit_configuration": asdict(fitc),
        "truth_log_parameters": TRUTH.tolist(),
        "seed": seed,
        "fit": fit,
        "metrics": metrics,
        "independent_closures": closures,
        "checks": checks,
        "forecast_veriphysics": "REVIEW"
        if all(k["status"] == "passed" for k in forecast_checks)
        else "REJECT",
        "veriphysics": "REVIEW" if all(k["status"] == "passed" for k in checks) else "REJECT",
        "production_approved": False,
        "field_validation": False,
        "bounded_local_sensitivity_sample_count": len(sample_params),
        "limitations": "Finer truth grid and structural perturbation reduce exact inverse crime; same synthetic model family, no independent measured reservoir. Local noise-conditioned covariance/samples omit model discrepancy and are not posterior or calibrated coverage.",
    }
    (folder / "inverse_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    days = np.arange(1, fitc.reports + 1) * fitc.report_days
    fig, axs = plt.subplots(3, 2, figsize=(11, 10), layout="constrained")
    for j, ax in enumerate(axs.flat):
        ax.errorbar(
            days, obs.values[:, j], yerr=obs.sigma[j], fmt="o", ms=4, label="noisy finer truth"
        )
        ax.plot(days, b[:, j], label="nominal")
        ax.plot(days, f[:, j], label="frozen fit")
        if sample_predictions:
            lo, hi = (
                np.min(np.asarray(sample_predictions), axis=0)[:, j],
                np.max(np.asarray(sample_predictions), axis=0)[:, j],
            )
            ax.fill_between(days, lo, hi, alpha=0.2, label="local sensitivity range")
        ax.axvline(fitc.calibration_reports * fitc.report_days, color="k", ls="--")
        ax.set(title=CHANNELS[j], xlabel="days")
    axs.flat[0].legend(fontsize=8)
    fig.suptitle("Synthetic 3D history match | finer truth, early fit, locked changed controls")
    fig.savefig(folder / "history_match.png", dpi=140)
    plt.close(fig)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--starts", type=int, default=2)
    p.add_argument("--max-nfev", type=int, default=18)
    args = p.parse_args()
    run_inverse(args.out, args.starts, args.max_nfev)
