"""Abstract Gaussian white-noise null benchmark; no empirical or operational interpretation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import norm
from torch import nn

from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult

SEED = 1179231
N = 1201
LAGS = 8
HORIZONS = (1, 4, 10, 20, 40)
GROUPS = {
    "train": tuple(range(12)),
    "dev": tuple(range(12, 16)),
    "locked": tuple(range(16, 20)),
}
EPOCHS = 80


def generate(out):
    rng = np.random.default_rng(SEED)
    state = rng.standard_normal((20, N))
    np.savez_compressed(
        out / "trajectories.npz", state=state, time=np.arange(N), seed=SEED
    )


def verify_raw(state):
    if state.shape != (20, N) or not np.isfinite(state).all():
        raise ValueError("unexpected frozen trajectory shape or nonfinite values")
    if not np.array_equal(state, np.random.default_rng(SEED).standard_normal((20, N))):
        raise ValueError("frozen seeded white-noise path mismatch")


def audit_native(state):
    verify_raw(state)
    result = {}
    for h in HORIZONS:
        # Each x/y pair uses two unique samples, pairs at a fixed horizon are disjoint.
        a = state[:, 0 : N - h : 2 * h].ravel()
        b = state[:, h : N : 2 * h].ravel()
        if len(a) != len(b):
            first = min(len(a), len(b))
            a, b = a[:first], b[:first]
        values = np.r_[a, b]
        n = len(values)
        mean = float(values.mean())
        variance = float(values.var(ddof=1))
        corr = float(np.corrcoef(a, b)[0, 1])
        result[str(h)] = {
            "n": n,
            "pair_count": len(a),
            "mean": mean,
            "variance": variance,
            "mean_z": abs(mean) * np.sqrt(n),
            "variance_z": abs(variance - 1) / np.sqrt(2 / (n - 1)),
            "lag_correlation": corr,
            "correlation_z": abs(np.arctanh(corr)) * np.sqrt(len(a) - 3),
        }
    return result


def windows(state, groups):
    x, y, g, t, level = [], [], [], [], []
    for group in groups:
        for origin in range(LAGS - 1, N - max(HORIZONS), 2):
            x.append(state[group, origin - LAGS + 1 : origin + 1])
            y.append(state[group, origin + np.asarray(HORIZONS)])
            g.append(group)
            t.append(origin)
            level.append(state[group, origin])
    return tuple(np.asarray(a) for a in (x, y, g, t, level))


def model():
    return nn.Sequential(
        nn.Linear(LAGS, 64),
        nn.GELU(),
        nn.Linear(64, 64),
        nn.GELU(),
        nn.Linear(64, len(HORIZONS)),
    )


def gate(name, value, tolerance):
    return SurrogateGateResult(
        name, bool(value <= tolerance), float(value), float(tolerance)
    ).to_dict()


def fit(out):
    with np.load(out / "trajectories.npz", allow_pickle=False) as d:
        state = d["state"]
    native = audit_native(state)
    train, dev, locked = [windows(state, g) for g in GROUPS.values()]
    x, y = train[:2]
    xm, xs, ym, ys = x.mean(0), x.std(0), y.mean(0), y.std(0)
    xn, yn = (x - xm) / xs, (y - ym) / ys
    ridge = np.linalg.solve(xn.T @ xn + np.eye(LAGS), xn.T @ yn)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    net = model()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001)
    xt, yt = [torch.as_tensor(v, dtype=torch.float32) for v in (xn, yn)]
    dx, dy = [
        torch.as_tensor(v, dtype=torch.float32)
        for v in ((dev[0] - xm) / xs, (dev[1] - ym) / ys)
    ]
    rng = torch.Generator().manual_seed(SEED + 1)
    curve = []
    for _ in range(EPOCHS):
        net.train()
        for idx in torch.randperm(len(xt), generator=rng).split(256):
            optimizer.zero_grad()
            loss = (net(xt[idx]) - yt[idx]).square().mean()
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            curve.append(
                [
                    float((net(xt) - yt).square().mean()),
                    float((net(dx) - dy).square().mean()),
                ]
            )

    def predict(data):
        z = (data[0] - xm) / xs
        with torch.no_grad():
            neural = net(torch.as_tensor(z, dtype=torch.float32)).numpy() * ys + ym
        return neural, z @ ridge * ys + ym

    dnet, _ = predict(dev)
    width = np.quantile(np.abs(dnet - dev[1]), 0.9, axis=0, method="higher")
    exact_width = np.full(len(HORIZONS), norm.ppf(0.95))
    torch.save(
        {"state_dict": net.state_dict(), "seed": SEED, "epochs": EPOCHS},
        out / "model.pt",
    )
    np.savez_compressed(
        out / "normalizers.npz",
        xm=xm,
        xs=xs,
        ym=ym,
        ys=ys,
        ridge=ridge,
        dev_width=width,
        exact_width=exact_width,
    )
    np.savez_compressed(out / "curve.npz", loss=np.asarray(curve))
    pred, linear = predict(locked)
    np.savez_compressed(
        out / "locked_predictions.npz",
        model=pred,
        ridge=linear,
        target=locked[1],
        group=locked[2],
        origin=locked[3],
        current_level=locked[4],
        dev_width=width,
        exact_width=exact_width,
    )
    gates, metrics = [], {}
    for i, h in enumerate(HORIZONS):
        delta = locked[1][:, i]
        err = pred[:, i] - delta
        scores = [
            float(np.sqrt(np.mean(e**2))) for e in (err, linear[:, i] - delta, delta)
        ]
        coverage = float(np.mean(np.abs(err) <= width[i]))
        exact_coverage = float(np.mean(np.abs(delta) <= exact_width[i]))
        metrics[str(h)] = {
            "rmse": scores[0],
            "ridge_rmse": scores[1],
            "optimal_conditional_mean_rmse": scores[2],
            "rmse_over_irreducible_population_rmse": scores[0],
            "exact_population_rmse": 1.0,
            "train_mean_rmse": float(np.sqrt(np.mean((ym[i] - delta) ** 2))),
            "persistence_rmse": float(np.sqrt(np.mean((locked[4] - delta) ** 2))),
            "empirical_dev_interval_coverage": coverage,
            "exact_gaussian_interval_coverage": exact_coverage,
            "empirical_halfwidth": width[i],
            "exact_gaussian_halfwidth": exact_width[i],
            "locked_group_rmse": {
                str(g): float(np.sqrt(np.mean(err[locked[2] == g] ** 2)))
                for g in GROUPS["locked"]
            },
        }
        gates += [
            gate(f"h={h}:mean_z", native[str(h)]["mean_z"], 4.0),
            gate(f"h={h}:variance_z", native[str(h)]["variance_z"], 4.0),
            gate(f"h={h}:correlation_z", native[str(h)]["correlation_z"], 4.0),
            gate(f"h={h}:beats_conditional_mean", scores[0], scores[2]),
            gate(f"h={h}:dev_coverage_shortfall", max(0.0, 0.9 - coverage), 0.08),
        ]
    gates.append(
        SurrogateGateResult(
            "physical_validation",
            None,
            detail="Mathematical stochastic null; no external measurement.",
        ).to_dict()
    )
    report = {
        "case": "white_noise_null_holdout",
        "seed": SEED,
        "epochs": EPOCHS,
        "horizons": HORIZONS,
        "parameters": sum(p.numel() for p in net.parameters()),
        "groups": GROUPS,
        "window_counts": {
            k: len(v[0]) for k, v in zip(GROUPS, (train, dev, locked), strict=True)
        },
        "native": native,
        "metrics": metrics,
        "gates": gates,
        "status": "REJECT" if any(g["passed"] is False for g in gates) else "REVIEW",
    }
    (out / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(report["status"], report["parameters"], report["window_counts"])


def plot(out):
    import matplotlib.pyplot as plt

    r = json.loads((out / "report.json").read_text())
    with np.load(out / "trajectories.npz", allow_pickle=False) as d:
        state = d["state"][16]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    ax[0].plot(state, lw=0.7)
    ax[0].set(title="Held-out mathematical white noise", xlabel="Step", ylabel="State")
    for key, name in (
        ("rmse", "MLP"),
        ("ridge_rmse", "Ridge"),
        ("train_mean_rmse", "Train mean"),
        ("persistence_rmse", "Persistence"),
        ("optimal_conditional_mean_rmse", "Conditional mean"),
        ("exact_population_rmse", "Irreducible population RMSE"),
    ):
        ax[1].plot(
            HORIZONS,
            [r["metrics"][str(h)][key] for h in HORIZONS],
            marker="o",
            label=name,
        )
    ax[1].set(title="Locked error", xlabel="Horizon", ylabel="RMSE")
    ax[1].legend(fontsize=7)
    for key, name in (
        ("empirical_dev_interval_coverage", "Dev-calibrated"),
        ("exact_gaussian_interval_coverage", "Exact Gaussian"),
    ):
        ax[2].plot(
            HORIZONS,
            [r["metrics"][str(h)][key] for h in HORIZONS],
            marker="o",
            label=name,
        )
    ax[2].axhline(0.9, ls="--", color="black")
    ax[2].set(
        title="Locked marginal coverage",
        xlabel="Horizon",
        ylabel="Coverage",
        ylim=(0.7, 1.0),
    )
    ax[2].legend(fontsize=7)
    fig.savefig(out / "forecast.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--fit-existing", action="store_true")
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if not a.fit_existing:
        if (a.out / "trajectories.npz").exists():
            raise FileExistsError("refuse to overwrite frozen paths")
        generate(a.out)
    else:
        hashes = json.loads((a.out / "sha256.json").read_text())
        if (
            hashlib.sha256((a.out / "trajectories.npz").read_bytes()).hexdigest()
            != hashes["trajectories.npz"]
        ):
            raise ValueError("frozen trajectory checksum mismatch")
        if (a.out / "model.pt").exists():
            raise FileExistsError("refuse to overwrite checkpoint")
    if not a.generate_only:
        fit(a.out)
        plot(a.out)
    files = sorted(
        p for p in a.out.iterdir() if p.is_file() and p.name != "sha256.json"
    )
    (a.out / "sha256.json").write_text(
        json.dumps(
            {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
