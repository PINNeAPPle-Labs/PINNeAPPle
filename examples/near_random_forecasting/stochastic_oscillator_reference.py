"""Run the dimensionless stochastic oscillator trajectory campaign; no physical certification."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pinneapple_systems.time_series.forecast_lab.double_well_reference import conformal_radius
from pinneapple_systems.time_series.forecast_lab.stochastic_oscillator_reference import (
    HORIZONS,
    conditional_mean,
    generate,
    study,
    windows,
)


class Forecast(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))
        self.net = nn.Sequential(nn.Linear(32, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 7))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(out, *, generate_only=False, fit_existing=False):
    out.mkdir(parents=True, exist_ok=True)
    data_path = out / "data.npz"
    if not fit_existing:
        if data_path.exists():
            raise FileExistsError("refusing overwrite of frozen trajectories")
        results = study()
        data = generate()
        np.savez_compressed(data_path, **data)
        (out / "reference.json").write_text(json.dumps(results, indent=2))
        (out / "data.sha256").write_text(digest(data_path))
    if generate_only:
        return
    if digest(data_path) != (out / "data.sha256").read_text():
        raise ValueError("frozen dataset digest mismatch")
    if (out / "model.pt").exists():
        raise FileExistsError("refuse overwrite of trained checkpoint")
    with np.load(data_path) as f:
        data = dict(f)
    sets = {key: windows(data["obs"], data[key]) for key in ("train", "dev", "locked")}
    x, y, _ = sets["train"]
    mean, std = x.mean(axis=0), x.std(axis=0)
    ridge_x = np.column_stack([np.ones(len(x)), (x - mean) / std])
    penalty = np.eye(ridge_x.shape[1])
    penalty[0, 0] = 0
    ridge = np.linalg.solve(ridge_x.T @ ridge_x + penalty, ridge_x.T @ y)
    torch.set_num_threads(1)
    torch.manual_seed(11417)
    model = Forecast(mean, std)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    tx, ty = torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    start = time.perf_counter()
    for _ in range(80):
        for idx in torch.randperm(len(tx)).split(128):
            loss = (model(tx[idx]) - ty[idx]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    seconds = time.perf_counter() - start
    model.eval()
    torch.save(model.state_dict(), out / "model.pt")
    with torch.no_grad():
        preds = {key: model(torch.tensor(value[0], dtype=torch.float32)).numpy() for key, value in sets.items()}
    radius = conformal_radius(preds["dev"], sets["dev"][1])
    rows = {}
    for key in sets:
        inp, truth, origins = sets[key]
        pred = preds[key]
        baselines = {"known_law": conditional_mean(inp, float(data["noise_scale"]), origins), "mean": np.broadcast_to(y.mean(axis=0), truth.shape), "persistence": np.repeat(inp[:, -1, None], len(HORIZONS), axis=1),
                     "ridge": np.column_stack([np.ones(len(inp)), (inp - mean) / std]) @ ridge}
        rmse = {name: np.sqrt(np.mean((p - truth) ** 2, axis=0)).tolist()
                for name, p in {"model": pred, **baselines}.items()}
        rows[key] = {"windows": len(inp), "rmse": rmse,
                     "coverage": np.mean(np.abs(pred - truth) <= radius, axis=0).tolist(),
                     "trajectory_ids": np.unique(origins[:, 0]).tolist()}
        np.savez_compressed(out / f"{key}_predictions.npz", origins=origins, truth=truth,
                            predicted=pred, radius=radius, **baselines)
    from pinneapple_veriphysics.external_model import Field, ModelSchema, verify_external_model

    schema = ModelSchema(inputs=(Field("history", shape=(32,), unit="1"),),
                         outputs=(Field("future_observation", shape=(7,), unit="1"),))
    vp = verify_external_model(model, schema, batch=sets["locked"][0][::16]).to_dict()
    gates = {"beats_known_law_all_horizons": bool(np.all(np.asarray(rows["locked"]["rmse"]["model"])
                                                              < rows["locked"]["rmse"]["known_law"])),
             "beats_train_mean_all_horizons": bool(np.all(np.asarray(rows["locked"]["rmse"]["model"])
                                                              < rows["locked"]["rmse"]["mean"])),
             "beats_persistence_all_horizons": bool(np.all(np.asarray(rows["locked"]["rmse"]["model"])
                                                             < rows["locked"]["rmse"]["persistence"])),
             "beats_ridge_all_horizons": bool(np.all(np.asarray(rows["locked"]["rmse"]["model"])
                                                       < rows["locked"]["rmse"]["ridge"])),
             "coverage_at_least_0.85_all_horizons": bool(np.all(np.asarray(rows["locked"]["coverage"]) >= 0.85))}
    report = {"groups": 20, "epochs": 80, "seconds": seconds, "seed": 11417, "horizons": HORIZONS,
              "parameters": sum(p.numel() for p in model.parameters()), "observation_scale": float(data["noise_scale"]),
              "metrics": rows, "validation_radius": radius.tolist(), "gates": gates, "veriphysics": vp,
              "decision": "EXPERIMENTAL" if all(gates.values()) else "REJECT",
              "note": "Overlapping windows cluster within independent trajectories; no formal conformal guarantee or physical validation.",
              "sha256": {"dataset": digest(data_path), "checkpoint": digest(out / "model.pt")}}
    (out / "model_card.json").write_text(json.dumps(report, indent=2))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(10, 7))
    for group in data["locked"]:
        ax[0, 0].plot(data["time"], data["obs"][group], lw=0.7, label=str(group))
    ax[0, 0].set(title="Independent locked observations", xlabel="Dimensionless time")
    ax[0, 0].legend()
    for name, vals in rows["locked"]["rmse"].items():
        ax[0, 1].plot(HORIZONS, vals, ".-", label=name)
    ax[0, 1].set(xscale="log", title="Locked RMSE", xlabel="Horizon (samples)")
    ax[0, 1].legend()
    ax[1, 0].plot(HORIZONS, rows["locked"]["coverage"], ".-")
    ax[1, 0].axhline(0.9, ls="--")
    ax[1, 0].set(xscale="log", ylim=(0, 1.05), title="Empirical interval coverage")
    ref = json.loads((out / "reference.json").read_text())
    for name in ("quadrature_abs_error", "semigroup_abs_error"):
        ax[1, 1].loglog([int(j) for j in ref[name]], list(ref[name].values()), ".-", label=name)
    ax[1, 1].set(title="Independent transition subdivision study", xlabel="Substeps", ylabel="Absolute error")
    ax[1, 1].legend()
    fig.tight_layout()
    fig.savefig(out / "campaign.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--generate-only", action="store_true")
    mode.add_argument("--fit-existing", action="store_true")
    args = parser.parse_args()
    run(args.out, generate_only=args.generate_only, fit_existing=args.fit_existing)
