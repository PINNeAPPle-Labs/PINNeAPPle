"""Independent thin heat-spreader plate inverse benchmark; ordinary low-temperature lab only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.fft import dctn, idctn
from scipy.interpolate import RegularGridInterpolator
from scipy.special import logsumexp

from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult

SEED = 12317
SIGMA = 0.5
GROUPS = {
    "train": tuple(range(12)),
    "dev": tuple(range(12, 16)),
    "locked": tuple(range(16, 20)),
}
SENSOR_FRACTIONS = np.array(
    [
        [0.1, 1 / 6],
        [0.5, 1 / 6],
        [0.9, 1 / 6],
        [0.7, 0.5],
        [0.9, 5 / 6],
        [0.5, 5 / 6],
        [0.1, 5 / 6],
        [0.3, 11 / 12],
        [0.3, 0.5],
        [0.2, 2 / 3],
        [0.75, 0.25],
        [0.6, 2 / 3],
    ]
)
TABLE_H = np.array([4.0, 6.0, 9.0, 13.0, 19.0, 28.0, 40.0, 60.0])
H_GRID = np.geomspace(4.0, 60.0, 161)
DRAWS = 2048
# geometry vector: lx, ly, thickness, k, heater center fraction x/y, heater physical lx/ly, power, ambient
REFERENCE = np.array([0.1, 0.06, 0.001, 200.0, 0.3, 0.5, 0.02, 0.02, 3.0, 23.0])


def region(g):
    lx, ly, _, _, cx, cy, wx, wy, _, _ = g
    return cx * lx - wx / 2, cx * lx + wx / 2, cy * ly - wy / 2, cy * ly + wy / 2


def coef(a, b, length, modes):
    freq = np.arange(modes) * np.pi / length
    c = np.empty(modes)
    c[0] = (b - a) / length
    c[1:] = 2 * (np.sin(freq[1:] * b) - np.sin(freq[1:] * a)) / (length * freq[1:])
    return c


def spectral(g, h, modes=192):
    lx, ly, t, k, _, _, wx, wy, p, _ = g
    a, b, c, d = region(g)
    q = p / (wx * wy) * np.outer(coef(c, d, ly, modes), coef(a, b, lx, modes))
    nx = np.arange(modes) * np.pi / lx
    ny = np.arange(modes) * np.pi / ly
    return q / (k * t * (ny[:, None] ** 2 + nx[None, :] ** 2) + 2 * h)


def spectrum_at(g, coeff, x, y, cartesian=False):
    lx, ly, *_ = g
    cy = np.cos(np.asarray(y)[:, None] * np.arange(len(coeff)) * np.pi / ly)
    cx = np.cos(np.asarray(x)[:, None] * np.arange(coeff.shape[1]) * np.pi / lx)
    if cartesian:
        return g[-1] + cy @ coeff @ cx.T
    return g[-1] + np.einsum("im,mn,in->i", cy, coeff, cx, optimize=True)


def fv(g, h, nx, ny):
    """Neumann cell-center finite volumes, exact rectangular cell overlap and DCT diagonalization."""
    lx, ly, t, k, _, _, wx, wy, p, air = g
    dx, dy = lx / nx, ly / ny
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dy
    a, b, c, d = region(g)
    ox = np.maximum(0.0, np.minimum(x + dx / 2, b) - np.maximum(x - dx / 2, a))
    oy = np.maximum(0.0, np.minimum(y + dy / 2, d) - np.maximum(y - dy / 2, c))
    source = p / (wx * wy) * np.outer(oy, ox) / (dx * dy)
    ex = 4 * np.sin(np.arange(nx) * np.pi / (2 * nx)) ** 2 / dx**2
    ey = 4 * np.sin(np.arange(ny) * np.pi / (2 * ny)) ** 2 / dy**2
    rise = idctn(
        dctn(source, norm="ortho") / (k * t * (ey[:, None] + ex[None, :]) + 2 * h),
        norm="ortho",
    )
    xp = np.pad(rise, ((0, 0), (1, 1)), mode="edge")
    yp = np.pad(rise, ((1, 1), (0, 0)), mode="edge")
    lap = (xp[:, 2:] - 2 * rise + xp[:, :-2]) / dx**2 + (
        yp[2:] - 2 * rise + yp[:-2]
    ) / dy**2
    residual = -k * t * lap + 2 * h * rise - source
    ledger = {
        "input_W": float(source.sum() * dx * dy),
        "face_loss_W": float(2 * h * rise.sum() * dx * dy),
        "energy_relative": float(abs(2 * h * rise.sum() * dx * dy - p) / p),
        "local_relative_l2": float(np.linalg.norm(residual) / np.linalg.norm(source)),
    }
    return x, y, rise + air, ledger


def sensor_fv(g, h, nx=48, ny=30):
    x, y, field, ledger = fv(g, h, nx, ny)
    xy = SENSOR_FRACTIONS * g[:2]
    sample = RegularGridInterpolator((y, x), field, bounds_error=True)(xy[:, ::-1])
    return sample, field, ledger


def study():
    g = REFERENCE.copy()
    xy = SENSOR_FRACTIONS * g[:2]
    ref = spectrum_at(g, spectral(g, 15.0, 384), xy[:, 0], xy[:, 1])
    spec = [
        float(
            np.max(
                np.abs(spectrum_at(g, spectral(g, 15.0, n), xy[:, 0], xy[:, 1]) - ref)
            )
        )
        for n in (48, 96, 192)
    ]
    errors = []
    ledgers = []
    for nx, ny in ((24, 15), (48, 30), (96, 60), (192, 120)):
        sample, _, ledger = sensor_fv(g, 15.0, nx, ny)
        errors.append(float(np.sqrt(np.mean((sample - ref) ** 2))))
        ledgers.append(ledger)
    uniform = g.copy()
    uniform[4:8] = [0.5, 0.5, g[0], g[1]]
    _, _, field, _ = fv(uniform, 15.0, 48, 30)
    expected = g[-1] + g[-2] / (2 * 15 * g[0] * g[1])
    return {
        "sensor_rmse_C": errors,
        "mesh_cells": [[24, 15], [48, 30], [96, 60], [192, 120]],
        "spectral_sensor_max_difference_C": spec,
        "spectral_modes": [48, 96, 192],
        "ledgers": ledgers,
        "uniform_heat_analytic_max_error_C": float(np.max(np.abs(field - expected))),
    }


def generate(out):
    rng = np.random.default_rng(SEED)
    geometry = rng.uniform(
        [0.09, 0.052, 0.0009, 180.0, 0.28, 0.45, 0.015, 0.015, 1.5, 20.0],
        [0.11, 0.068, 0.0012, 220.0, 0.38, 0.55, 0.023, 0.023, 3.5, 25.0],
        size=(20, 10),
    )
    h = rng.uniform(10.0, 25.0, size=20)
    coords = []
    truth = []
    fields = []
    for g, q in zip(geometry, h, strict=True):
        xy = SENSOR_FRACTIONS * g[:2]
        coords.append(xy)
        coeff = spectral(g, q, 192)
        truth.append(spectrum_at(g, coeff, xy[:, 0], xy[:, 1]))
        x = (np.arange(96) + 0.5) * g[0] / 96
        y = (np.arange(60) + 0.5) * g[1] / 60
        fields.append(spectrum_at(g, coeff, x, y, cartesian=True))
    truth = np.asarray(truth)
    observed = truth + SIGMA * rng.normal(size=truth.shape)
    np.savez_compressed(
        out / "source.npz",
        geometry=geometry,
        h=h,
        sensor_xy=np.asarray(coords),
        truth=truth,
        observed=observed,
        field=np.asarray(fields),
        fraction_xy=SENSOR_FRACTIONS,
        field_x_fraction=(np.arange(96) + 0.5) / 96,
        field_y_fraction=(np.arange(60) + 0.5) / 60,
    )
    (out / "study.json").write_text(json.dumps(study(), indent=2) + "\n")


def posterior(grid_predictions, observation, prior_center, prior_std, seed):
    # Equal log spacing: prior is Gaussian on log h, not on h.
    ll = -0.5 * np.sum(((grid_predictions[:, :8] - observation) / SIGMA) ** 2, axis=1)
    lw = ll - 0.5 * ((np.log(H_GRID) - prior_center) / prior_std) ** 2
    w = np.exp(lw - logsumexp(lw))
    rng = np.random.default_rng(seed)
    ix = rng.choice(len(H_GRID), DRAWS, p=w)
    return (
        w,
        H_GRID[ix],
        grid_predictions[ix, 8:] + SIGMA * rng.normal(size=(DRAWS, 4)),
        w @ grid_predictions,
    )


def gate(name, value, tolerance):
    return SurrogateGateResult(
        name, bool(value <= tolerance), float(value), float(tolerance)
    ).to_dict()


def fit(out):
    with np.load(out / "source.npz", allow_pickle=False) as d:
        geometry, h, truth, observed, fields = [
            d[k] for k in ("geometry", "h", "truth", "observed", "field")
        ]
    prior_center = float(np.log(h[list(GROUPS["train"])]).mean())
    prior_std = max(0.3, float(2 * np.log(h[list(GROUPS["train"])]).std(ddof=1)))
    preds = []
    tables = []
    true_ledgers = []
    direct_p = []
    table_p = []
    direct_draw = []
    table_draw = []
    direct_noise = []
    table_noise = []
    direct_mu = []
    table_mu = []
    direct_hot = []
    table_hot = []
    map_fields = []
    for i, g in enumerate(geometry):
        gp = np.stack([sensor_fv(g, v)[0] for v in H_GRID])
        tp = np.stack([sensor_fv(g, v)[0] for v in TABLE_H])
        ti = np.stack([np.interp(H_GRID, TABLE_H, tp[:, j]) for j in range(12)], axis=1)
        w, d, n, mu = posterior(
            gp, observed[i, :8], prior_center, prior_std, SEED + i + 1
        )
        tw, td, tn, tmu = posterior(
            ti, observed[i, :8], prior_center, prior_std, SEED + 101 + i
        )
        direct_p.append(w)
        table_p.append(tw)
        direct_draw.append(d)
        table_draw.append(td)
        direct_noise.append(n)
        table_noise.append(tn)
        direct_mu.append(mu)
        table_mu.append(tmu)
        preds.append(gp)
        tables.append(tp)
        _, _, ledger = sensor_fv(g, h[i], 96, 60)
        true_ledgers.append(ledger)
        _, field, _ = sensor_fv(g, H_GRID[np.argmax(w)], 96, 60)
        map_fields.append(field)
        direct_hot.append(float(field.max()))
        _, field_t, _ = sensor_fv(g, H_GRID[np.argmax(tw)], 96, 60)
        table_hot.append(float(field_t.max()))
    direct_mu = np.asarray(direct_mu)
    table_mu = np.asarray(table_mu)
    direct_noise = np.asarray(direct_noise)
    table_noise = np.asarray(table_noise)
    direct_draw = np.asarray(direct_draw)
    table_draw = np.asarray(table_draw)

    def widths(noisy, mean):
        lower, u = np.quantile(noisy, [0.05, 0.95], axis=1)
        return np.maximum(mean[:, 8:] - lower, u - mean[:, 8:])

    dev = np.asarray(GROUPS["dev"])
    locked = np.asarray(GROUPS["locked"])
    dw, tw = widths(direct_noise, direct_mu), widths(table_noise, table_mu)

    # Calibration against dev sensor residuals only; heldout sensors in locked cases untouched.
    def calibrate(w, mu):
        return max(
            1.0,
            float(
                np.quantile(
                    np.abs(observed[dev, 8:] - mu[dev, 8:]) / w[dev],
                    0.9,
                    method="higher",
                )
            ),
        )

    df, tf = calibrate(dw, direct_mu), calibrate(tw, table_mu)
    dw *= df
    tw *= tf
    metrics = {}
    native = study()
    gates = [
        gate("uniform_analytic", native["uniform_heat_analytic_max_error_C"], 1e-8),
        gate("native_energy", max(v["energy_relative"] for v in true_ledgers), 1e-9),
        gate(
            "native_local_balance",
            max(v["local_relative_l2"] for v in true_ledgers),
            1e-7,
        ),
        gate("finest_sensor_rmse_C", native["sensor_rmse_C"][-1], 0.05),
    ]
    for i in locked:
        row = {}
        for name, draw, mu, w, hot in (
            ("direct", direct_draw, direct_mu, dw, direct_hot),
            ("table", table_draw, table_mu, tw, table_hot),
        ):
            interval = np.quantile(draw[i], [0.05, 0.5, 0.95])
            err = float(abs(interval[1] - h[i]) / h[i])
            rmse = float(np.sqrt(np.mean((mu[i, 8:] - truth[i, 8:]) ** 2)))
            hotspot_error = float(abs(hot[i] - fields[i].max()))
            row[name] = {
                "h_true": float(h[i]),
                "h_90": interval.tolist(),
                "h_relative_error": err,
                "heldout_sensor_rmse_C": rmse,
                "map_hotspot_abs_error_C": hotspot_error,
                "noisy_coverage": float(
                    np.mean(np.abs(observed[i, 8:] - mu[i, 8:]) <= w[i])
                ),
            }
            gates += [
                gate(f"{i}:{name}:h_relative_error", err, 0.1),
                gate(f"{i}:{name}:heldout_sensor_rmse_C", rmse, 1.0),
                gate(f"{i}:{name}:hotspot_error_C", hotspot_error, 1.0),
            ]
        metrics[str(i)] = row
    for name, mu, w in (("direct", direct_mu, dw), ("table", table_mu, tw)):
        cov = float(np.mean(np.abs(observed[locked, 8:] - mu[locked, 8:]) <= w[locked]))
        gates.append(gate(f"{name}:coverage_shortfall", max(0.0, 0.9 - cov), 0.15))
    gates.append(
        SurrogateGateResult(
            "physical_validation",
            None,
            detail="Synthetic thin plate; no external thermal observations.",
        ).to_dict()
    )
    np.savez_compressed(
        out / "posterior.npz",
        h_grid=H_GRID,
        table_h=TABLE_H,
        direct_predictions=preds,
        table_predictions=tables,
        direct_weights=direct_p,
        table_weights=table_p,
        direct_draws=direct_draw,
        table_draws=table_draw,
        direct_mean=direct_mu,
        table_mean=table_mu,
        direct_width=dw,
        table_width=tw,
        map_fields=map_fields,
        prior_center=prior_center,
        prior_std=prior_std,
    )
    r = {
        "case": "plate_h_independent_inverse",
        "groups": GROUPS,
        "seed": SEED,
        "prior_center_log_h": prior_center,
        "prior_std_log_h": prior_std,
        "grid_points": len(H_GRID),
        "posterior_draws": DRAWS,
        "native_study": native,
        "native_ledgers": true_ledgers,
        "dev_interval_factor": {"direct": df, "table": tf},
        "locked": metrics,
        "gates": gates,
        "status": "REJECT" if any(g["passed"] is False for g in gates) else "REVIEW",
    }
    (out / "report.json").write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    print(r["status"], r["dev_interval_factor"])


def plot(out):
    import matplotlib.pyplot as plt

    with (
        np.load(out / "source.npz", allow_pickle=False) as d,
        np.load(out / "posterior.npz", allow_pickle=False) as p,
    ):
        i = 16
        g = d["geometry"][i]
        extent = [0, g[0] * 1000, 0, g[1] * 1000]
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
        im = ax[0].imshow(d["field"][i], extent=extent, origin="lower")
        xy = d["sensor_xy"][i] * 1000
        ax[0].scatter(*xy[:8].T, s=8, c="w")
        ax[0].scatter(*xy[8:].T, s=8, c="k")
        ax[0].set(title="Independent spectral truth (°C)", xlabel="x (mm)")
        fig.colorbar(im, ax=ax[0])
        im = ax[1].imshow(
            p["map_fields"][i] - d["field"][i],
            extent=extent,
            origin="lower",
            cmap="coolwarm",
        )
        ax[1].set(title="Direct MAP field error (°C)", xlabel="x (mm)")
        fig.colorbar(im, ax=ax[1])
        ax[2].plot(H_GRID, p["direct_weights"][i], label="Direct FV")
        ax[2].plot(H_GRID, p["table_weights"][i], label="8-knot table")
        ax[2].axvline(d["h"][i], ls="--", c="black", label="Synthetic truth")
        ax[2].set(title="Held-out geometry h posterior", xlabel="h (W/m²K)")
        ax[2].legend(fontsize=7)
        fig.savefig(out / "plate.png", dpi=150)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--generate-only", action="store_true")
    mode.add_argument("--fit-existing", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if not a.fit_existing:
        if (a.out / "source.npz").exists():
            raise FileExistsError("refuse overwrite source")
        generate(a.out)
        (a.out / "source.sha256").write_text(
            hashlib.sha256((a.out / "source.npz").read_bytes()).hexdigest()
        )
    if a.generate_only:
        return
    if (
        hashlib.sha256((a.out / "source.npz").read_bytes()).hexdigest()
        != (a.out / "source.sha256").read_text()
    ):
        raise ValueError("frozen data hash mismatch")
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
