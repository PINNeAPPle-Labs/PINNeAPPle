"""Historical yearly sunspot-number backtest on the original public-domain release."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult

SOURCE = "https://raw.githubusercontent.com/statsmodels/statsmodels/v0.14.4/statsmodels/datasets/sunspots/sunspots.csv"
SHA256 = "f67889b1d9002cd5227f0e0ef54e35b419cdd85a31279adef6f73fb41e5c0a9b"
BLOCKS = {"train": (1700, 1889), "dev": (1890, 1949), "locked": (1950, 2008)}
HORIZONS = (1, 2, 4, 5)
LAGS = 12
SEED = 9231
EPOCHS = 80


def load_source(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("source checksum mismatch")
    a = np.loadtxt(path, delimiter=",", skiprows=1)
    if a.shape != (309, 2) or not np.array_equal(a[:, 0], np.arange(1700, 2009)):
        raise ValueError("unexpected annual historical records")
    if not np.isfinite(a).all() or np.any(a[:, 1] < 0):
        raise ValueError("invalid historical sunspot number")
    return a[:, 0].astype(int), a[:, 1]


def windows(year, value, block):
    # Every input and every target must lie inside a single chronological block.
    lo, hi = block
    x, y, origin = [], [], []
    for t in range(LAGS - 1, len(year) - max(HORIZONS)):
        if year[t - LAGS + 1] >= lo and year[t + max(HORIZONS)] <= hi:
            x.append(value[t - LAGS + 1 : t + 1])
            y.append(value[t + np.asarray(HORIZONS)])
            origin.append(year[t])
    return tuple(np.asarray(v) for v in (x, y, origin))


def gate(name, value, tolerance):
    return SurrogateGateResult(
        name, bool(value <= tolerance), float(value), float(tolerance)
    ).to_dict()


def fit(data, out):
    year, value = load_source(data)
    train, dev, locked = [windows(year, value, b) for b in BLOCKS.values()]
    x, y = train[:2]
    center = float(value[year <= BLOCKS["train"][1]].mean())
    scale = float(value[year <= BLOCKS["train"][1]].std())
    xn, yn = (x - center) / scale, (y - center) / scale
    # Center regressions by training means; intercept unpenalized.
    xm, ym = xn.mean(0), yn.mean(0)
    z = xn - xm
    ridge = np.linalg.solve(z.T @ z + np.eye(LAGS), z.T @ (yn - ym))
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    net = nn.Sequential(nn.Linear(LAGS, 16), nn.GELU(), nn.Linear(16, len(HORIZONS)))
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001)
    xt, yt = [torch.as_tensor(v, dtype=torch.float32) for v in (xn, yn)]
    dx, dy = [
        torch.as_tensor((v - center) / scale, dtype=torch.float32) for v in dev[:2]
    ]
    rng = torch.Generator().manual_seed(SEED + 1)
    curve = []
    for _ in range(EPOCHS):
        net.train()
        for idx in torch.randperm(len(xt), generator=rng).split(32):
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

    def predict(d):
        z = (d[0] - center) / scale
        with torch.no_grad():
            model = (
                net(torch.as_tensor(z, dtype=torch.float32)).numpy() * scale + center
            )
        linear = ((z - xm) @ ridge + ym) * scale + center
        persistence = np.repeat(d[0][:, -1:], len(HORIZONS), axis=1)
        seasonal = d[0][:, np.asarray(HORIZONS) - 11 + LAGS - 1]
        mean = np.full_like(model, center)
        return model, linear, persistence, seasonal, mean

    dnet = predict(dev)[0]
    halfwidth = np.quantile(np.abs(dnet - dev[1]), 0.9, axis=0, method="higher")
    torch.save(
        {"state_dict": net.state_dict(), "seed": SEED, "epochs": EPOCHS},
        out / "model.pt",
    )
    np.savez_compressed(
        out / "normalizers.npz",
        center=center,
        scale=scale,
        xm=xm,
        ym=ym,
        ridge=ridge,
        dev_halfwidth=halfwidth,
    )
    np.savez_compressed(out / "curve.npz", loss=np.asarray(curve))
    np.savez_compressed(
        out / "dataset.npz",
        year=year,
        value=value,
        train_x=train[0],
        train_y=train[1],
        train_origin=train[2],
        dev_x=dev[0],
        dev_y=dev[1],
        dev_origin=dev[2],
        locked_x=locked[0],
        locked_y=locked[1],
        locked_origin=locked[2],
    )
    pred = predict(locked)
    np.savez_compressed(
        out / "locked_predictions.npz",
        model=pred[0],
        ridge=pred[1],
        persistence=pred[2],
        seasonal=pred[3],
        train_mean=pred[4],
        target=locked[1],
        origin=locked[2],
        halfwidth=halfwidth,
    )
    metrics, gates = {}, []
    for i, h in enumerate(HORIZONS):
        target = locked[1][:, i]
        scores = {
            name: float(np.sqrt(np.mean((v[:, i] - target) ** 2)))
            for name, v in zip(
                ("model", "ridge", "persistence", "seasonal11", "train_mean"),
                pred,
                strict=True,
            )
        }
        coverage = float(np.mean(np.abs(pred[0][:, i] - target) <= halfwidth[i]))
        metrics[str(h)] = {
            "rmse": scores,
            "coverage": coverage,
            "dev_halfwidth": float(halfwidth[i]),
            "model_rmse_over_train_std": scores["model"] / scale,
            "model_bias": float(np.mean(pred[0][:, i] - target)),
        }
        gates += [
            gate(
                f"h={h}:beats_all_baselines",
                scores["model"],
                min(v for k, v in scores.items() if k != "model"),
            ),
            gate(f"h={h}:nonnegative", max(0.0, float(-pred[0][:, i].min())), 0.0),
            gate(f"h={h}:coverage_shortfall", max(0.0, 0.9 - coverage), 0.1),
        ]
    gates.append(
        SurrogateGateResult(
            "physical_validation",
            None,
            detail="Historical empirical statistical backtest without physical equations.",
        ).to_dict()
    )
    r = {
        "case": "sunspots_historical_blocks",
        "source_url": SOURCE,
        "source_sha256": SHA256,
        "source_license": "public domain; NOAA NGDC via statsmodels v0.14.4",
        "source_units": "yearly sunspot number",
        "blocks": BLOCKS,
        "horizons_years": HORIZONS,
        "lags": LAGS,
        "epochs": EPOCHS,
        "seed": SEED,
        "parameters": sum(p.numel() for p in net.parameters()),
        "train_mean": center,
        "train_std": scale,
        "window_counts": {
            k: len(v[0]) for k, v in zip(BLOCKS, (train, dev, locked), strict=True)
        },
        "metrics": metrics,
        "gates": gates,
        "status": "REJECT" if any(g["passed"] is False for g in gates) else "REVIEW",
    }
    (out / "report.json").write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    print(r["status"], r["parameters"], r["window_counts"])


def plot(out):
    import matplotlib.pyplot as plt

    with (
        np.load(out / "dataset.npz", allow_pickle=False) as d,
        np.load(out / "locked_predictions.npz", allow_pickle=False) as p,
    ):
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained")
        ax[0].plot(d["year"], d["value"], color="#365D7D", lw=0.8)
        for label, (lo, hi) in BLOCKS.items():
            ax[0].axvspan(lo, hi, alpha=0.08, label=label)
        ax[0].legend()
        ax[0].set(
            title="Historical public record",
            xlabel="Year",
            ylabel="Yearly sunspot number",
        )
        for key in ("target", "model", "ridge", "persistence", "seasonal"):
            ax[1].plot(p["origin"] + 1, p[key][:, 0], lw=0.9, label=key)
        ax[1].set(
            title="Locked one-year retrospective forecast",
            xlabel="Target year",
            ylabel="Yearly sunspot number",
        )
        ax[1].legend(fontsize=7)
        fig.savefig(out / "historical_backtest.png", dpi=150)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out / "model.pt").exists():
        raise FileExistsError("refuse to overwrite frozen trained checkpoint")
    fit(a.data, a.out)
    plot(a.out)
    (a.out / "sha256.json").write_text(
        json.dumps(
            {
                v.name: hashlib.sha256(v.read_bytes()).hexdigest()
                for v in sorted(a.out.iterdir())
                if v.is_file() and v.name != "sha256.json"
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
