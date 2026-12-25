"""Independent dimensionless Mackey-Glass trajectory forecasting audit.

The three source noise labels are observation-noise experiments on the same
trajectory groups, not three independent datasets. No operational interpretation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import solve_ivp
from torch import nn

from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult, relative_l2

SEED = 9231
DT = 3.0
TAU = 17.0
N = 601
LAGS = 12
HORIZONS = (1, 2, 4, 8, 16)
NOISE = (0.01, 0.1, 0.3)
GROUPS = {
    "train": tuple(range(12)),
    "dev": tuple(range(12, 16)),
    "locked": tuple(range(16, 20)),
}
EPOCHS = 80


def rhs(state, delayed):
    return 0.2 * delayed / (1.0 + delayed**10) - 0.1 * state


def history(parameters, t):
    center, amplitude, phase = parameters
    return center + amplitude * np.sin(2 * np.pi * t / TAU + phase)


def integrate(parameters, times):
    """Method of steps: integrate one delay interval at a time with dense DOP853 history."""
    segments = []
    initial = float(history(parameters, 0.0))
    for start in np.arange(0.0, times[-1], TAU):
        stop = min(start + TAU, times[-1])

        def f(t, state):
            lag = t - TAU
            if lag <= 0:
                delayed = history(parameters, lag)
            else:
                idx = min(int(lag / TAU), len(segments) - 1)
                delayed = segments[idx](lag)[0]
            return [rhs(state[0], delayed)]

        solution = solve_ivp(
            f,
            (start, stop),
            [initial],
            method="DOP853",
            rtol=2e-11,
            atol=2e-12,
            dense_output=True,
        )
        if not solution.success:
            raise RuntimeError(solution.message)
        segments.append(solution.sol)
        initial = solution.y[0, -1]
    result = np.array(
        [segments[min(int(t / TAU), len(segments) - 1)](t)[0] for t in times]
    )
    if not np.isfinite(result).all() or np.min(result) < 0:
        raise ValueError("invalid mathematical trajectory")
    return result[:, None]


def rk4(parameters, dt, n):
    """Independent fixed-grid RK4 with linear interpolation of already computed delay history."""
    if dt >= TAU:
        raise ValueError("step must be smaller than delay")
    result = np.empty(n + 1)
    result[0] = history(parameters, 0.0)

    def delayed(t, i):
        lag = t - TAU
        if lag <= 0:
            return history(parameters, lag)
        j = int(np.floor(lag / dt))
        if j + 1 > i:
            raise ValueError("noncausal interpolation")
        q = lag / dt - j
        return (1 - q) * result[j] + q * result[j + 1]

    for i in range(n):
        t, u = i * dt, result[i]
        a = rhs(u, delayed(t, i))
        b = rhs(u + dt * a / 2, delayed(t + dt / 2, i))
        c = rhs(u + dt * b / 2, delayed(t + dt / 2, i))
        d = rhs(u + dt * c, delayed(t + dt, i))
        result[i + 1] = u + dt * (a + 2 * b + 2 * c + d) / 6
    return result[:, None]


def study():
    times = np.linspace(0.0, 34.0, 69)
    initial = np.array([1.2, 0.07, 1.0])
    reference = integrate(initial, times)
    steps = [0.5, 0.25, 0.125, 0.0625]
    errors = [
        relative_l2(rk4(initial, dt, round(34 / dt))[:: round(0.5 / dt)], reference)
        for dt in steps
    ]
    equilibrium = np.array([1.0, 0.0, 0.0])
    # On the first delay interval the forcing is constant for a constant history.
    h = np.array([1.2, 0.0, 0.0])
    t = np.arange(18.0)
    equilibrium_forcing = 2 * 1.2 / (1 + 1.2**10)
    analytic = equilibrium_forcing + (1.2 - equilibrium_forcing) * np.exp(-0.1 * t)
    return {
        "relative_l2": errors,
        "step_sizes": steps,
        "observed_order": [float(np.log2(a / b)) for a, b in pairwise(errors)],
        "equilibrium_rhs_l2": abs(rhs(1.0, 1.0)),
        "equilibrium_error": float(np.max(np.abs(integrate(equilibrium, times) - 1.0))),
        "first_interval_analytic_l2": relative_l2(integrate(h, t)[:, 0], analytic),
    }


def generate(out):
    rng = np.random.default_rng(SEED)
    initial = rng.uniform([0.85, 0.03, 0.0], [1.35, 0.13, 2 * np.pi], size=(20, 3))
    times = np.arange(N) * DT
    # A 510-time-unit transient is part of the same history evolution, not reset at the cut.
    burn = 510.0
    clean = np.stack([integrate(h, times + burn) for h in initial])
    scale = clean[list(GROUPS["train"])].reshape(-1, 1).std(axis=0)
    observed = np.stack(
        [clean + noise * scale * rng.normal(size=clean.shape) for noise in NOISE]
    )
    np.savez_compressed(
        out / "trajectories.npz",
        time=times,
        initial_history_parameters=initial,
        transient=burn,
        delay=TAU,
        clean=clean,
        observed=observed,
        clean_train_scale=scale,
        noise=NOISE,
    )
    return clean, observed


def windows(clean, observed, groups):
    xx, yy, ids, labels, origins = [], [], [], [], []
    for noise_id, noise in enumerate(NOISE):
        for group in groups:
            for t in range(LAGS - 1, len(clean[group]) - max(HORIZONS), 2):
                # last observed sample is t; targets are clean states strictly in its future
                xx.append(
                    np.r_[
                        observed[noise_id, group, t - LAGS + 1 : t + 1].ravel(), noise
                    ]
                )
                yy.append(clean[group, t + np.asarray(HORIZONS)].ravel())
                ids.append(group)
                labels.append(noise_id)
                origins.append(t)
    return tuple(np.asarray(a) for a in (xx, yy, ids, labels, origins))


def model():
    return nn.Sequential(
        nn.Linear(LAGS + 1, 64),
        nn.GELU(),
        nn.Linear(64, 64),
        nn.GELU(),
        nn.Linear(64, len(HORIZONS)),
    )


def check(gate, value, tolerance):
    return SurrogateGateResult(
        gate, bool(value <= tolerance), float(value), float(tolerance)
    ).to_dict()


def fit(out):
    with np.load(out / "trajectories.npz", allow_pickle=False) as a:
        clean, observed = a["clean"], a["observed"]
    train, dev, locked = [
        windows(clean, observed, groups) for groups in GROUPS.values()
    ]
    x, y = train[:2]
    xm, xs, ym, ys = x.mean(0), x.std(0), y.mean(0), y.std(0)
    xnorm, ynorm = (x - xm) / xs, (y - ym) / ys
    ridge = np.linalg.solve(xnorm.T @ xnorm + np.eye(xnorm.shape[1]), xnorm.T @ ynorm)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    net = model()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001)
    xt, yt = [torch.as_tensor(v, dtype=torch.float32) for v in (xnorm, ynorm)]
    dvx, dvy = [
        torch.as_tensor(v, dtype=torch.float32)
        for v in ((dev[0] - xm) / xs, (dev[1] - ym) / ys)
    ]
    curve = []
    generator = torch.Generator().manual_seed(SEED + 1)
    for _ in range(EPOCHS):
        net.train()
        for idx in torch.randperm(len(xt), generator=generator).split(256):
            optimizer.zero_grad()
            loss = (net(xt[idx]) - yt[idx]).square().mean()
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            curve.append(
                [
                    float((net(xt) - yt).square().mean()),
                    float((net(dvx) - dvy).square().mean()),
                ]
            )

    def predict(data):
        with torch.no_grad():
            neural = (
                net(torch.as_tensor((data[0] - xm) / xs, dtype=torch.float32)).numpy()
                * ys
                + ym
            )
        linear = (data[0] - xm) / xs @ ridge * ys + ym
        persistence = np.tile(data[0][:, -2:-1], (1, len(HORIZONS)))
        return neural, linear, persistence

    dp = predict(dev)[0]
    # Empirical dev-only marginal intervals, not formal independent conformal coverage:
    # adjacent windows and noise replicas are dependent.
    widths = np.stack(
        [
            np.quantile(
                np.abs(dp[dev[3] == j] - dev[1][dev[3] == j]),
                0.9,
                axis=0,
                method="higher",
            )
            for j in range(len(NOISE))
        ]
    )
    torch.save(
        {"state_dict": net.state_dict(), "epochs": EPOCHS, "seed": SEED},
        out / "model.pt",
    )
    np.savez_compressed(
        out / "normalizers.npz",
        xm=xm,
        xs=xs,
        ym=ym,
        ys=ys,
        ridge=ridge,
        interval_halfwidth=widths,
    )
    np.savez_compressed(out / "curve.npz", loss=np.asarray(curve))
    model_pred, linear, persistence = predict(locked)
    np.savez_compressed(
        out / "locked_predictions.npz",
        model=model_pred,
        ridge=linear,
        persistence=persistence,
        target=locked[1],
        group=locked[2],
        noise_id=locked[3],
        origin=locked[4],
        halfwidth=widths,
    )
    metrics, gates = {}, []
    for j, noise in enumerate(NOISE):
        selected = locked[3] == j
        metrics[str(noise)] = {}
        for i, horizon in enumerate(HORIZONS):
            k = slice(i, i + 1)
            truth = locked[1][selected, k]
            error = model_pred[selected, k] - truth
            rel = relative_l2(model_pred[selected, k], truth)
            baselines = [
                relative_l2(p[selected, k], truth) for p in (linear, persistence)
            ]
            coverage = float(np.mean(np.abs(error) <= widths[j, k]))
            metrics[str(noise)][str(horizon)] = {
                "rmse_by_state": np.sqrt(np.mean(error**2, axis=0)).tolist(),
                "relative_l2": rel,
                "ridge_l2": baselines[0],
                "persistence_l2": baselines[1],
                "marginal_coverage": coverage,
                "interval_halfwidth": widths[j, k].tolist(),
                "group_rmse": {
                    str(g): float(
                        np.sqrt(np.mean(error[locked[2][selected] == g] ** 2))
                    )
                    for g in GROUPS["locked"]
                },
            }
            tag = f"noise={noise},h={horizon}"
            gates += [
                check(tag + ":accuracy_local", rel, 0.1),
                check(tag + ":beats_train_ridge", rel, baselines[0]),
                check(tag + ":coverage_shortfall", max(0.0, 0.9 - coverage), 0.05),
            ]
    gates.append(
        check("native_equilibrium_strict", study()["equilibrium_error"], 1e-10)
    )
    gates.append(
        check(
            "native_first_interval_analytic",
            study()["first_interval_analytic_l2"],
            1e-8,
        )
    )
    gates.append(
        SurrogateGateResult(
            "trajectory_equation_residual",
            None,
            detail="Separate multi-horizon forecasts are not a continuous trajectory.",
        ).to_dict()
    )
    gates.append(
        SurrogateGateResult(
            "physical_validation",
            None,
            detail="Abstract numerical dynamics; no empirical physical observations.",
        ).to_dict()
    )
    report = {
        "case": "mackey_glass_trajectory_holdout",
        "source_aliases": [
            "forecast:mackey_glass_noise0.01",
            "forecast:mackey_glass_noise0.1",
            "forecast:mackey_glass_noise0.3",
        ],
        "seed": SEED,
        "dt": DT,
        "epochs": EPOCHS,
        "parameters": sum(p.numel() for p in net.parameters()),
        "noise": NOISE,
        "horizons": HORIZONS,
        "groups": GROUPS,
        "window_counts": {
            k: len(v[0]) for k, v in zip(GROUPS, (train, dev, locked), strict=True)
        },
        "study": study(),
        "metrics": metrics,
        "gates": gates,
        "status": "REJECT" if any(g["passed"] is False for g in gates) else "REVIEW",
    }
    (out / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(report["status"], report["parameters"], report["window_counts"])
    return report


def plot(out):
    import matplotlib.pyplot as plt

    report = json.loads((out / "report.json").read_text())
    with np.load(out / "trajectories.npz", allow_pickle=False) as a:
        state = a["clean"][16]
    with np.load(out / "curve.npz", allow_pickle=False) as c:
        curve = c["loss"]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    ax[0].plot(np.arange(len(state)) * DT, state[:, 0], lw=0.7)
    ax[0].set(
        title="Held-out mathematical path", xlabel="Dimensionless time", ylabel="x"
    )
    for noise in NOISE:
        m = report["metrics"][str(noise)]
        ax[1].plot(
            np.asarray(HORIZONS) * DT,
            [m[str(h)]["relative_l2"] for h in HORIZONS],
            marker="o",
            label=f"noise {noise}",
        )
    ax[1].axhline(0.1, ls="--", color="black")
    ax[1].set(
        title="Locked forecast horizon",
        xlabel="Dimensionless time",
        ylabel="Relative L2",
    )
    ax[1].legend()
    ax[2].semilogy(curve[:, 0], label="Train")
    ax[2].semilogy(curve[:, 1], label="Dev")
    ax[2].set(title="Fixed 80-epoch fit", xlabel="Epoch", ylabel="Normalized MSE")
    ax[2].legend()
    fig.savefig(out / "forecast.png", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--generate-only", action="store_true")
    p.add_argument("--fit-existing", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.fit_existing:
        if (args.out / "trajectories.npz").exists():
            raise FileExistsError("refuse to overwrite frozen trajectories")
        generate(args.out)
        (args.out / "study.json").write_text(json.dumps(study(), indent=2) + "\n")
    if args.fit_existing:
        expected = json.loads((args.out / "sha256.json").read_text())
        for name in ("trajectories.npz", "study.json"):
            if (
                hashlib.sha256((args.out / name).read_bytes()).hexdigest()
                != expected[name]
            ):
                raise ValueError("frozen source data checksum mismatch")
        if (args.out / "model.pt").exists():
            raise FileExistsError("refuse to overwrite previously fitted checkpoint")
    if not args.generate_only:
        fit(args.out)
        plot(args.out)
    files = sorted(
        p for p in args.out.iterdir() if p.is_file() and p.name != "sha256.json"
    )
    (args.out / "sha256.json").write_text(
        json.dumps(
            {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
