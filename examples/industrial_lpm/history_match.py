"""Conservative native 2-D waterflood and synthetic history-matching workflow."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pinneapple_simulation.oilfield.history_match import (
    CHANNELS,
    LIMITATIONS,
    HistoryMatchConfig,
    evaluate_history,
    fit_history,
    observation_values,
    simulate_history,
    split_observations,
    synthetic_observations,
)

from .industrial_geometry import validate_hex

CASE_NAME = "reservoir_history_match_fv"
FIELDS = {"overpressure_pa": "Pa", "water_saturation": "fraction"}


def config_for(g, o):
    p = dict(o)
    x = np.log([p.pop("base_permeability_scale"), p.pop("channel_contrast")])
    return HistoryMatchConfig(**g, **p), x


def geometry(c):
    # True horizontal FV centers; single-layer brick envelope, no vertical flow.
    axes = (
        np.linspace(0, c.length_m, c.nx + 1),
        np.linspace(0, c.width_m, c.ny + 1),
        np.array([0.0, c.thickness_m]),
    )
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    ids = np.arange(np.prod(grid.shape[:3])).reshape(grid.shape[:3])
    cells = [
        [
            ids[i, j, 0],
            ids[i + 1, j, 0],
            ids[i + 1, j + 1, 0],
            ids[i, j + 1, 0],
            ids[i, j, 1],
            ids[i + 1, j, 1],
            ids[i + 1, j + 1, 1],
            ids[i, j + 1, 1],
        ]
        for i in range(c.nx)
        for j in range(c.ny)
    ]
    return validate_hex(grid.reshape(-1, 3), cells)


def write_native(r, folder):
    c = r.config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    mesh = geometry(c)
    query = mesh.nodes[mesh.cells].mean(axis=1)
    target = np.column_stack(
        ((r.pressure_pa[-1] - c.reference_pressure_pa).ravel(), r.saturation[-1].ravel())
    )
    mesh.export(folder)
    np.savez_compressed(
        folder / "native_fields.npz",
        log_params=r.log_params,
        permeability_m2=r.permeability_m2,
        facies=r.facies,
        time_s=r.time_s,
        saturation=r.saturation,
        pressure_pa=r.pressure_pa,
        report_rate_m3_s=r.report_rate_m3_s,
        report_face_flux_m3_s=r.report_face_flux_m3_s,
        step_time_s=r.step_time_s,
        step_rate_m3_s=r.step_rate_m3_s,
        step_producer_sw=r.step_producer_sw,
        step_water_out_m3_s=r.step_water_out_m3_s,
        water_in_m3=r.water_in_m3,
        water_out_m3=r.water_out_m3,
        oil_out_m3=r.oil_out_m3,
        relative_water_residual=r.relative_water_residual,
        relative_oil_residual=r.relative_oil_residual,
        lpm_query_m=query,
        lpm_target=target,
        report_observation_values=observation_values(r),
    )
    meta = {
        "solver": "PINNeAPPle 2-D conservative TPFA pressure/phase transport",
        "configuration": asdict(c),
        "log_permeability_parameters": r.log_params.tolist(),
        "diagnostics": r.diagnostics(),
        "query_semantics": "Horizontal cell centers in single-layer mesh; pressure target is excess over reference gauge",
        "limitations": LIMITATIONS,
    }
    (folder / "provenance.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    return mesh, query, target


def native_fields(g, o, folder):
    c, x = config_for(g, o)
    return write_native(simulate_history(c, x), folder)


def audit_reference(path, c, x, query, target):
    """Independent native mass ledger, known facies, report pressure flux and target audit."""
    with np.load(path, allow_pickle=False) as d:
        a = dict(d)
    keys = (
        "log_params",
        "permeability_m2",
        "facies",
        "time_s",
        "saturation",
        "pressure_pa",
        "report_rate_m3_s",
        "report_face_flux_m3_s",
        "step_time_s",
        "step_rate_m3_s",
        "step_producer_sw",
        "step_water_out_m3_s",
        "water_in_m3",
        "water_out_m3",
        "oil_out_m3",
        "lpm_query_m",
        "lpm_target",
        "report_observation_values",
    )
    if any(k not in a or not np.isfinite(a[k]).all() for k in keys):
        raise ValueError("missing or nonfinite reservoir evidence")
    reports = a["time_s"]
    times = a["step_time_s"]
    n = len(reports)
    saturation = a["saturation"]
    pressure = a["pressure_pa"]
    rate = a["step_rate_m3_s"]
    swprod = a["step_producer_sw"]
    wout = a["step_water_out_m3_s"]
    if (
        n != c.reports + 1
        or saturation.shape != (n, c.nx, c.ny)
        or pressure.shape != saturation.shape
        or not np.allclose(reports, np.arange(n) * c.report_days * 86400.0, rtol=0, atol=1e-7)
        or np.any(np.diff(times) <= 0)
        or times[0] != 0.0
        or not np.isclose(times[-1], reports[-1], rtol=0, atol=1e-6)
        or not (rate.shape == swprod.shape == wout.shape == (len(times) - 1,))
        or saturation.min() < -1e-10
        or saturation.max() > 1.0 + 1e-10
        or swprod.min() < 0
        or swprod.max() > 1
        or not np.allclose(saturation[0], c.initial_water, atol=1e-12, rtol=0)
    ):
        raise ValueError("native grid/time/phase domain mismatch")
    idx = np.searchsorted(times, reports - 1e-6)
    if not np.allclose(times[idx], reports, atol=1e-6, rtol=0):
        raise ValueError("native report boundaries not actual step times")
    dt = np.diff(times)
    mid = 0.5 * (times[:-1] + times[1:])
    schedule = np.asarray(c.rate_schedule)
    interval = np.minimum(c.reports - 1, np.floor(mid / (c.report_days * 86400.0)).astype(int))
    if not np.allclose(rate, schedule[interval], rtol=0, atol=1e-12) or not np.allclose(
        a["report_rate_m3_s"], np.r_[schedule[0], schedule], rtol=0, atol=1e-12
    ):
        raise ValueError("native rate schedule mismatch")
    fw = (
        swprod**2
        / c.water_viscosity_pa_s
        / (swprod**2 / c.water_viscosity_pa_s + (1 - swprod) ** 2 / c.oil_viscosity_pa_s)
    )
    if not np.allclose(wout, rate * fw, rtol=1e-10, atol=1e-11):
        raise ValueError("native phase production ledger mismatch")
    qi = np.r_[0.0, np.cumsum(dt * rate)][idx]
    qw = np.r_[0.0, np.cumsum(dt * wout)][idx]
    qo = np.r_[0.0, np.cumsum(dt * (rate - wout))][idx]
    for k, expected in (("water_in_m3", qi), ("water_out_m3", qw), ("oil_out_m3", qo)):
        if not np.allclose(a[k], expected, rtol=1e-9, atol=1e-7):
            raise ValueError("native cumulative phase ledger mismatch")
    pv = c.porosity * c.length_m * c.width_m * c.thickness_m / (c.nx * c.ny)
    delta = (saturation.sum(axis=(1, 2)) - saturation[0].sum()) * pv
    scale = np.maximum(c.nx * c.ny * pv, qi)
    rw = (delta - qi + qw) / scale
    ro = (-delta + qo) / scale
    base, contrast = np.exp(x)
    grid_x, grid_y = np.meshgrid(
        (np.arange(c.nx) + 0.5) / c.nx, (np.arange(c.ny) + 0.5) / c.ny, indexing="ij"
    )
    facies = np.broadcast_to((np.arange(c.ny) == c.ny // 2)[None, :], (c.nx, c.ny))
    k = (
        base
        * 1e-12
        * (1.0 + 0.15 * np.sin(2 * np.pi * grid_x) * np.cos(2 * np.pi * grid_y))
        * np.where(facies, contrast, 1.0)
    )
    if (
        not np.allclose(a["log_params"], x, rtol=0, atol=1e-12)
        or not np.array_equal(a["facies"], facies)
        or not np.allclose(a["permeability_m2"], k, rtol=1e-12, atol=0)
    ):
        raise ValueError("native permeability/facies mismatch")
    dx, dy = c.length_m / c.nx, c.width_m / c.ny
    s = saturation
    conductivity = k[None, :, :] * (
        s**2 / c.water_viscosity_pa_s + (1 - s) ** 2 / c.oil_viscosity_pa_s
    )
    transx = (
        2 * c.thickness_m * dy / dx / (1 / conductivity[:, :-1, :] + 1 / conductivity[:, 1:, :])
    )
    transy = (
        2 * c.thickness_m * dx / dy / (1 / conductivity[:, :, :-1] + 1 / conductivity[:, :, 1:])
    )
    qx = transx * (pressure[:, :-1, :] - pressure[:, 1:, :])
    qy = transy * (pressure[:, :, :-1] - pressure[:, :, 1:])
    qface = np.column_stack((qx.reshape(n, -1), qy.reshape(n, -1)))
    if not np.allclose(qface, a["report_face_flux_m3_s"], rtol=1e-8, atol=1e-11):
        raise ValueError("native report Darcy flux mismatch")
    div = np.zeros_like(s)
    div[:, :-1, :] += qx
    div[:, 1:, :] -= qx
    div[:, :, :-1] += qy
    div[:, :, 1:] -= qy
    rhs = np.zeros_like(s)
    rhs[:, 0, c.ny // 2] = a["report_rate_m3_s"]
    rhs[:, -1, c.ny // 2] = -a["report_rate_m3_s"]
    pres = float(np.max(np.abs(div - rhs) / a["report_rate_m3_s"][:, None, None]))
    if not np.allclose(pressure[:, -1, c.ny // 2], c.reference_pressure_pa, rtol=0, atol=1e-7):
        raise ValueError("native pressure gauge mismatch")
    X, Y = np.meshgrid((np.arange(c.nx) + 0.5) * dx, (np.arange(c.ny) + 0.5) * dy, indexing="ij")
    expected_q = np.column_stack((X.ravel(), Y.ravel(), np.full(c.nx * c.ny, c.thickness_m / 2)))
    expected_t = np.column_stack(((pressure[-1] - c.reference_pressure_pa).ravel(), s[-1].ravel()))
    fp = s[:, -1, c.ny // 2]
    obs = np.column_stack(
        (
            (pressure[:, 0, c.ny // 2] - c.reference_pressure_pa) / 1e5,
            (pressure[:, c.nx // 2, 0] - c.reference_pressure_pa) / 1e5,
            fp**2
            / c.water_viscosity_pa_s
            / (fp**2 / c.water_viscosity_pa_s + (1 - fp) ** 2 / c.oil_viscosity_pa_s),
            s[:, c.nx // 2, c.ny // 2],
            s[:, c.nx // 2, 0],
        )
    )
    if (
        not np.allclose(a["report_observation_values"], obs, rtol=1e-12, atol=1e-10)
        or not np.allclose(a["lpm_query_m"], expected_q, rtol=0, atol=1e-10)
        or not np.allclose(a["lpm_target"], expected_t, rtol=0, atol=1e-8)
        or not np.allclose(query, expected_q, rtol=1e-6, atol=1e-6)
        or not np.allclose(target, expected_t, rtol=1e-6, atol=1e-7)
    ):
        raise ValueError("native reservoir target mapping or observations mismatch")
    return max(float(np.abs(rw).max()), float(np.abs(ro).max()), pres)


def audit_native(path, g, o, query, target):
    c, x = config_for(g, o)
    return audit_reference(path, c, x, query, target)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Heterogeneous 2-D two-phase reference for history matching",
        domain="civil reservoir modelling",
        fields=FIELDS,
        field_scale=(1e7, 1.0),
        characteristic_length_m=400.0,
        geometry_params={
            "length_m": (260.0, 340.0),
            "width_m": (150.0, 210.0),
            "thickness_m": (7.0, 9.0),
        },
        operating_params={
            "rate_m3_s": (0.018, 0.026),
            "base_permeability_scale": (0.7, 2.0),
            "channel_contrast": (1.5, 7.0),
        },
        tolerance=0.15,
        reference={
            "name": "PINNeAPPle 2-D conservative TPFA and fractional-flow FV",
            "implements": "solver",
            "provenance": "Native pressure, water saturation, recorded actual rates and phase ledger",
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("unsafe native label")
        mesh, q, t = native_fields(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        return pp.lpm.case(spec, points=mesh.points, normals=mesh.normals, query=q, target=t)

    return p, simulate


def run_inverse(out, *, starts=3, max_nfev=28, seed=17):
    """Run synthetic inverse demonstration with frozen estimate and future validation."""
    import matplotlib

    from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = HistoryMatchConfig()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    truth_x = np.log([1.4, 5.0])
    truth = simulate_history(c, truth_x)
    obs = synthetic_observations(truth, seed=seed)
    cal, hold = split_observations(obs, c.calibration_reports)
    # Fit receives only early data; future data is passed to evaluation afterward.
    fit = fit_history(c, cal, starts=starts, max_nfev=max_nfev)
    fitted, nominal, metrics = evaluate_history(c, fit["log_estimate"], cal, hold)
    closures = {}
    for name, r in (("truth", truth), ("fitted", fitted), ("nominal", nominal)):
        _, q, t = write_native(r, out / name)
        closures[name] = audit_reference(out / name / "native_fields.npz", c, r.log_params, q, t)
    checks = [
        SurrogateGateResult(
            "native." + name + ".phase_pressure_closure",
            value <= 1e-8,
            value,
            1e-8,
            "Independent FV phase storage and report Darcy divergence",
        ).to_dict()
        for name, value in closures.items()
    ]
    checks.extend(
        [
            SurrogateGateResult(
                "history_match.heldout_weighted_rmse",
                metrics["heldout_rmse"] <= 2.0,
                metrics["heldout_rmse"],
                2.0,
                "Predeclared synthetic future residual threshold in noise sigma units",
            ).to_dict(),
            SurrogateGateResult(
                "history_match.heldout_baseline",
                metrics["heldout_rmse"] < metrics["baseline_heldout_rmse"],
                metrics["heldout_rmse"],
                metrics["baseline_heldout_rmse"],
                "Frozen estimate beats nominal model on untouched future observations",
            ).to_dict(),
        ]
    )
    verdict = "REVIEW" if all(ch["status"] == "passed" for ch in checks) else "REJECT"
    np.savez_compressed(
        out / "observations_and_predictions.npz",
        channels=np.array(CHANNELS),
        sigma=obs.sigma,
        calibration_report_indices=cal.report_indices,
        calibration_observations=cal.values,
        holdout_report_indices=hold.report_indices,
        holdout_observations=hold.values,
        fitted_prediction=observation_values(fitted)[1:],
        nominal_prediction=observation_values(nominal)[1:],
        synthetic_truth_values=observation_values(truth)[1:],
    )
    summary = {
        "configuration": asdict(c),
        "seed": seed,
        "truth_log_parameters": truth_x.tolist(),
        "fit": fit,
        "metrics": metrics,
        "verified_native_closure": closures,
        "checks": checks,
        "veriphysics": verdict,
        "production_approved": False,
        "limitations": LIMITATIONS,
    }
    (out / "inverse_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    fig, axs = plt.subplots(3, 2, figsize=(11, 10), layout="constrained")
    days = np.arange(1, c.reports + 1) * c.report_days
    for j, ax in enumerate(axs.flat[: len(CHANNELS)]):
        ax.errorbar(
            days,
            obs.values[:, j],
            yerr=obs.sigma[j],
            fmt="o",
            label="noisy synthetic observations",
            ms=4,
        )
        ax.plot(days, observation_values(nominal)[1:, j], label="nominal")
        ax.plot(days, observation_values(fitted)[1:, j], label="frozen fit")
        ax.axvline(
            c.report_days * c.calibration_reports, color="k", linestyle="--", label="fit cutoff"
        )
        ax.set_title(CHANNELS[j])
        ax.set_xlabel("days")
    axs.flat[-1].axis("off")
    axs.flat[0].legend(fontsize=8)
    fig.suptitle("Synthetic history match: early calibration / untouched future")
    fig.savefig(out / "history_match.png", dpi=130)
    plt.close(fig)
    fig, axs = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    for j, (name, r) in enumerate((("truth", truth), ("fitted", fitted), ("nominal", nominal))):
        im = axs[0, j].imshow(
            r.permeability_m2.T * 1e12,
            origin="lower",
            vmin=0,
            vmax=max(truth.permeability_m2.max(), fitted.permeability_m2.max()) * 1e12,
        )
        axs[0, j].set_title(name + " k / 1e-12 m²")
        fig.colorbar(im, ax=axs[0, j], shrink=0.8)
        im = axs[1, j].imshow(r.saturation[-1].T, origin="lower", vmin=0, vmax=1)
        axs[1, j].set_title(name + " final saturation")
        fig.colorbar(im, ax=axs[1, j], shrink=0.8)
    fig.savefig(out / "reservoir_comparison.png", dpi=130)
    plt.close(fig)
    manifest = {
        str(p.relative_to(out)): {
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "bytes": p.stat().st_size,
        }
        for p in sorted(out.rglob("*"))
        if p.is_file()
    }
    (out / "artifact_manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--starts", type=int, default=3)
    parser.add_argument("--max-nfev", type=int, default=28)
    args = parser.parse_args()
    print(json.dumps(run_inverse(args.out, starts=args.starts, max_nfev=args.max_nfev), indent=2))
