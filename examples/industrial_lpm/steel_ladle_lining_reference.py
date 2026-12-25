"""Civil indicative steel ladle surface thermal/wear reference and pointwise surrogate campaign."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pinneapple_twin3d.wear.steel_ladle_lining_reference import SEED, case, study
from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult

GROUPS = {"train": list(range(12)), "dev": list(range(12, 16)), "locked": list(range(16, 20))}
STRIDE = 4


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(out):
    rng = np.random.default_rng(SEED)
    rows = rng.uniform(
        [0.92, 0.92, 0.9, 450.0, 0.005, 0.0], [1.08, 1.08, 1.1, 600.0, 0.03, 2 * np.pi], (20, 6)
    )
    (out / "parameters.json").write_text(
        json.dumps({"seed": SEED, "groups": GROUPS, "parameters": rows.tolist()}, indent=2)
    )
    (out / "study.json").write_text(json.dumps(study(), indent=2))
    hashes = {}
    for i, p in enumerate(rows):
        path = out / f"native_{i:02}.npz"
        if path.exists():
            raise FileExistsError("refuse overwrite")
        result = case(p)
        if (
            result["residual"].max() > 1e-9
            or result["max_step_residual"] > 1e-9
            or result["global_residual"] > 1e-9
        ):
            raise ValueError("native energy failed")
        np.savez_compressed(path, **result)
        hashes[path.name] = digest(path)
    (out / "hashes.json").write_text(json.dumps(hashes, indent=2))


def feature_target(d):
    n = len(d["area"])
    x = np.column_stack(
        [
            d["centers"],
            d["thickness"],
            np.eye(4)[d["zone"]],
            np.sin(d["local_angle"]),
            np.cos(d["local_angle"]),
            np.broadcast_to(d["parameters"], (n, 6)),
        ]
    )
    # All inputs are geometry and prescribed design parameters; no predicted labels reused.
    y = np.column_stack(
        [d["wear"], d["temperature"][:, -1] - 300, d["stored"], d["heat_in"], d["heat_out"]]
    )
    return x, y


class Surrogate(nn.Module):
    def __init__(self, xm, xs, ym, ys):
        super().__init__()
        for name, value in (("xm", xm), ("xs", xs), ("ym", ym), ("ys", ys)):
            self.register_buffer(name, torch.as_tensor(value, dtype=torch.float32))
        self.net = nn.Sequential(
            nn.Linear(len(xm), 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, len(ym))
        )

    def forward(self, x):
        return self.net((x - self.xm) / self.xs) * self.ys + self.ym


def fit(out):
    if (out / "model.pt").exists():
        raise FileExistsError("refuse overwrite")
    hashes = json.loads((out / "hashes.json").read_text())
    arrays = []
    mass_residual = []
    for i in range(20):
        p = out / f"native_{i:02}.npz"
        if digest(p) != hashes[p.name]:
            raise ValueError("native digest mismatch")
        with np.load(p) as data:
            arrays.append(feature_target(data))
            mass_residual.append(float(max(data["residual"].max(), data["global_residual"])))
    trainx = np.concatenate([arrays[i][0][::STRIDE] for i in GROUPS["train"]])
    trainy = np.concatenate([arrays[i][1][::STRIDE] for i in GROUPS["train"]])
    xm, xs = trainx.mean(0), trainx.std(0)
    ym, ys = trainy.mean(0), trainy.std(0)
    xs = np.maximum(xs, 1e-10)
    ys = np.maximum(ys, 1e-10)
    z = (trainx - xm) / xs
    target = (trainy - ym) / ys
    ridge = np.linalg.solve(z.T @ z + np.eye(z.shape[1]), z.T @ target)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    net = Surrogate(xm, xs, ym, ys)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    tx = torch.tensor(trainx, dtype=torch.float32)
    ty = torch.tensor(target, dtype=torch.float32)
    start = time.perf_counter()
    for _ in range(80):
        for idx in torch.randperm(len(tx)).split(256):
            loss = (net.net((tx[idx] - net.xm) / net.xs) - ty[idx]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    seconds = time.perf_counter() - start
    net.eval()
    torch.save(net.state_dict(), out / "model.pt")
    metrics = {}
    group_predictions = {}
    for key, ids in GROUPS.items():
        p, y, r = [], [], []
        for i in ids:
            x, t = arrays[i]
            with torch.no_grad():
                pred = net(torch.tensor(x, dtype=torch.float32)).numpy()
            base = ((x - xm) / xs @ ridge) * ys + ym
            p.append(pred)
            y.append(t)
            r.append(base)
        p, y, r = map(np.stack, (p, y, r))
        group_predictions[key] = (p, y, r)
        metrics[key] = {
            "model_scaled_rmse": np.sqrt(np.mean(((p - y) / ys) ** 2, axis=(0, 1))).tolist(),
            "ridge_scaled_rmse": np.sqrt(np.mean(((r - y) / ys) ** 2, axis=(0, 1))).tolist(),
            "native_cells": int(p.shape[0] * p.shape[1]),
            "model_rmse": np.sqrt(np.mean((p - y) ** 2, axis=(0, 1))).tolist(),
        }
    dev_p, dev_y, _ = group_predictions["dev"]
    # Dev-only empirical marginal radius; strongly correlated cells within four groups.
    radius = np.quantile(np.abs(dev_p - dev_y), 0.9, axis=(0, 1))
    p, y, r = group_predictions["locked"]
    coverage = np.mean(np.abs(p - y) <= radius, axis=(0, 1))
    predicted_residual = np.abs(p[:, :, 2] - p[:, :, 3] + p[:, :, 4]) / np.maximum(
        np.abs(p[:, :, 3]) + np.abs(p[:, :, 4]), 1
    )
    gates = [
        SurrogateGateResult(
            "native_energy", max(mass_residual) < 1e-9, max(mass_residual), 1e-9
        ).to_dict(),
        SurrogateGateResult(
            "all_targets_beat_ridge",
            bool(
                np.all(
                    np.asarray(metrics["locked"]["model_scaled_rmse"])
                    < metrics["locked"]["ridge_scaled_rmse"]
                )
            ),
        ).to_dict(),
        SurrogateGateResult("nonnegative_outputs", bool(np.all(p >= 0))).to_dict(),
        SurrogateGateResult(
            "surrogate_energy",
            float(predicted_residual.max()) < 0.02,
            float(predicted_residual.max()),
            0.02,
        ).to_dict(),
        SurrogateGateResult("coverage", bool(np.all(coverage >= 0.85))).to_dict(),
        SurrogateGateResult(
            "experimental_wear_validation", None, detail="Prescribed synthetic wear only"
        ).to_dict(),
    ]
    np.savez_compressed(
        out / "locked_predictions.npz",
        predicted=p,
        truth=y,
        ridge=r,
        radius=radius,
        group_ids=GROUPS["locked"],
    )
    report = {
        "groups": GROUPS,
        "epochs": 80,
        "seconds": seconds,
        "parameters": sum(p.numel() for p in net.parameters()),
        "training_cells": len(trainx),
        "stride": STRIDE,
        "targets": ["wear_m", "outer_rise_K", "stored_J_m2", "heat_in_J_m2", "heat_out_J_m2"],
        "metrics": metrics,
        "coverage": coverage.tolist(),
        "surrogate_max_energy_residual": float(predicted_residual.max()),
        "gates": gates,
        "decision": "REJECT" if any(g["passed"] is False for g in gates) else "REVIEW",
        "scope": "Indicative civil steel ladle surfaces and off-axis leg patches, isolated local planar columns, prescribed recession; no vacuum equipment, process operation, chemistry or life qualification.",
        "uncertainty": "Four dev geometry groups, correlated cells; no nominal coverage guarantee.",
        "checkpoint_sha256": digest(out / "model.pt"),
        "native_hashes": hashes,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    render(out)


def render(out):
    """Render archived results only (no native generation or fitting)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    with np.load(out / "locked_predictions.npz") as d:
        truth, pred = d["truth"][0], d["predicted"][0]
    with np.load(out / "native_16.npz") as d:
        # Existing y-up geometry converted to matplotlib z-up display only.
        vertices = d["vertices"][:, [0, 2, 1]]
        triangles = vertices[d["faces"]]
        face_cell = d["face_cell"]
    fig = plt.figure(figsize=(12, 10))
    panels = [
        (truth[:, 0] * 1000, truth[:, 0] * 1000, "Prescribed native recession (mm)", "viridis"),
        (pred[:, 0] * 1000, truth[:, 0] * 1000, "Rejected surrogate recession (mm)", "viridis"),
        (truth[:, 1] + 300, truth[:, 1] + 300, "Native outer-cell temperature (K)", "inferno"),
        (
            pred[:, 1] + 300,
            truth[:, 1] + 300,
            "Rejected surrogate outer-cell temperature (K)",
            "inferno",
        ),
    ]
    for j, (values, scale, title, cmap) in enumerate(panels):
        ax = fig.add_subplot(2, 2, j + 1, projection="3d")
        coll = Poly3DCollection(triangles, linewidths=0, cmap=cmap)
        coll.set_array(values[face_cell])
        coll.set_clim(float(scale.min()), float(scale.max()))
        ax.add_collection3d(coll)
        ax.auto_scale_xyz(vertices[:, 0], vertices[:, 1], vertices[:, 2])
        ax.set_box_aspect(np.ptp(vertices, axis=0))
        ax.view_init(elev=21, azim=35)
        ax.set(title=title, xlabel="x (m)", ylabel="z (m)", zlabel="height (m)")
        fig.colorbar(coll, ax=ax, shrink=0.6)
    fig.subplots_adjust(hspace=0.28, wspace=0.2, bottom=0.06, top=0.94)
    fig.savefig(out / "vessel.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--generate-only", action="store_true")
    mode.add_argument("--fit-existing", action="store_true")
    mode.add_argument("--render-only", action="store_true")
    opt = parser.parse_args()
    opt.out.mkdir(parents=True, exist_ok=True)
    if opt.render_only:
        render(opt.out)
    else:
        if not opt.fit_existing:
            generate(opt.out)
        if not opt.generate_only:
            fit(opt.out)
