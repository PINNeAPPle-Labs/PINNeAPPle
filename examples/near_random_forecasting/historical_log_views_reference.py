"""Fixed historical log10 aggregate-view backtest; no current activity or media data."""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pinneapple_systems.time_series.forecast_lab.historical_log_views_reference import (
    BLOCKS,
    HORIZONS,
    LAGS,
    SOURCE_SHA,
    SOURCE_URL,
    aggregate_views,
    digest,
    study_views,
    windows,
)
from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult

SEED = 11917
EPOCHS = 80


def generate(out):
    with urllib.request.urlopen(SOURCE_URL, timeout=120) as stream:
        days, summed, totals = aggregate_views(stream)
    study = study_views(days, summed, totals)
    np.savez_compressed(
        out / "data.npz",
        dates=days,
        summed_views=summed,
        entries=totals,
        values=np.log10(summed),
    )
    (out / "source.json").write_text(
        json.dumps(
            {
                "url": SOURCE_URL,
                "sha256": SOURCE_SHA,
                "license": "CC0-1.0, datasnaek Kaggle historical Trending YouTube Video Statistics",
                "source": "https://www.kaggle.com/datasets/datasnaek/youtube-new",
                "study": study,
            },
            indent=2,
        )
        + "\n"
    )
    (out / "data.sha256").write_text(digest(out / "data.npz"))


def gate(name, value, tolerance):
    return SurrogateGateResult(
        name, bool(value <= tolerance), float(value), float(tolerance)
    ).to_dict()


def model():
    return nn.Sequential(nn.Linear(LAGS, 16), nn.GELU(), nn.Linear(16, len(HORIZONS)))


def fit(out):
    if digest(out / "data.npz") != (out / "data.sha256").read_text():
        raise ValueError("frozen aggregate digest mismatch")
    with np.load(out / "data.npz", allow_pickle=False) as data:
        dates, values, summed, totals = [
            data[k] for k in ("dates", "values", "summed_views", "entries")
        ]
    if not np.array_equal(np.log10(summed), values):
        raise ValueError("aggregate log transform mismatch")
    study = study_views(dates, summed, totals)
    train, dev, locked = [windows(dates, values, k) for k in BLOCKS]
    lo, hi = BLOCKS["train"]
    selected = values[(dates >= lo) & (dates <= hi)]
    center, scale = float(selected.mean()), float(selected.std())
    x, y = train[:2]
    xn, yn = (x - center) / scale, (y - center) / scale
    xm, ym = xn.mean(0), yn.mean(0)
    z = xn - xm
    ridge = np.linalg.solve(z.T @ z + np.eye(LAGS), z.T @ (yn - ym))
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    net = model()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001)
    xt, yt = [torch.as_tensor(v, dtype=torch.float32) for v in (xn, yn)]
    dx, dy = [
        torch.as_tensor((v - center) / scale, dtype=torch.float32) for v in dev[:2]
    ]
    rng = torch.Generator().manual_seed(SEED + 1)
    curve = []
    for _ in range(EPOCHS):
        net.train()
        for idx in torch.randperm(len(xt), generator=rng).split(16):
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
            pred = net(torch.as_tensor(z, dtype=torch.float32)).numpy() * scale + center
        linear = ((z - xm) @ ridge + ym) * scale + center
        persistence = np.repeat(d[0][:, -1:], len(HORIZONS), axis=1)
        seasonal = d[0][:, np.asarray(HORIZONS) - 7 + LAGS - 1]
        mean = np.full_like(pred, center)
        return pred, linear, persistence, seasonal, mean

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
        out / "windows.npz",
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
                ("model", "ridge", "persistence", "seasonal7", "train_mean"),
                pred,
                strict=True,
            )
        }
        coverage = float(np.mean(np.abs(pred[0][:, i] - target) <= halfwidth[i]))
        metrics[str(h)] = {
            "rmse_log10_units": scores,
            "coverage": coverage,
            "dev_halfwidth": float(halfwidth[i]),
            "model_bias": float(np.mean(pred[0][:, i] - target)),
        }
        gates += [
            gate(
                f"h={h}:beats_all_baselines",
                scores["model"],
                min(v for k, v in scores.items() if k != "model"),
            ),
            gate(
                f"h={h}:nonnegative_log10", max(0.0, float(-pred[0][:, i].min())), 0.0
            ),
            gate(f"h={h}:coverage_shortfall", max(0.0, 0.9 - coverage), 0.1),
        ]
    gates.append(
        SurrogateGateResult(
            "physical_validation",
            None,
            detail="Retrospective aggregate statistics only.",
        ).to_dict()
    )
    report = {
        "case": "historical_log_views",
        "source_sha256": SOURCE_SHA,
        "units": "log10(sum of cumulative view counts of trending entries)",
        "blocks": BLOCKS,
        "horizons_calendar_days": HORIZONS,
        "seed": SEED,
        "epochs": EPOCHS,
        "parameters": sum(p.numel() for p in net.parameters()),
        "train_mean": center,
        "train_std": scale,
        "window_counts": {
            k: len(v[0]) for k, v in zip(BLOCKS, (train, dev, locked), strict=True)
        },
        "source_study": study,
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

    with (
        np.load(out / "data.npz", allow_pickle=False) as d,
        np.load(out / "locked_predictions.npz", allow_pickle=False) as p,
    ):
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
        ax[0].plot(d["dates"].astype("datetime64[D]"), d["values"], lw=0.8)
        ax[0].set(
            title="Historical daily aggregate", ylabel="log10 sum of listed views"
        )
        for key in ("target", "model", "ridge", "persistence", "seasonal"):
            ax[1].plot(
                p["origin"].astype("datetime64[D]") + np.timedelta64(1, "D"),
                p[key][:, 0],
                lw=0.9,
                label=key,
            )
        ax[1].set(
            title="Locked one-day retrospective forecast",
            ylabel="log10 sum of listed views",
        )
        ax[1].legend(fontsize=7)
        for axes in ax:
            axes.tick_params(axis="x", labelrotation=30)
        fig.savefig(out / "historical_backtest.png", dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--generate-only", action="store_true")
    mode.add_argument("--fit-existing", action="store_true")
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if not a.fit_existing:
        if (a.out / "data.npz").exists():
            raise FileExistsError("refuse to overwrite frozen aggregate")
        generate(a.out)
    if a.generate_only:
        return
    if (a.out / "model.pt").exists():
        raise FileExistsError("refuse to overwrite fitted checkpoint")
    fit(a.out)
    plot(a.out)
    (a.out / "sha256.json").write_text(
        json.dumps(
            {
                p.name: digest(p)
                for p in sorted(a.out.iterdir())
                if p.is_file() and p.name != "sha256.json"
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
