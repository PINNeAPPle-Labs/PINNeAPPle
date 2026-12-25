"""Actual abstract variational inequality dataset and educational model comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pinneapple_simulation.numerical_solvers.abstract_unilateral_variation import SEED, solve, study
from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult

GROUPS = {"train": list(range(12)), "dev": list(range(12, 16)), "locked": list(range(16, 20))}


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "dataset.npz").exists():
        raise FileExistsError("refuse overwrite")
    rng = np.random.default_rng(SEED)
    params = rng.uniform([0.7, 0.7, -0.5, -0.5, 0.03], [2.0, 2.0, 0.7, 0.7, 0.3], (20, 5))
    params[::2, -1] *= -1  # Both active and open in each fixed group.
    cases = [solve(p, 128) for p in params]
    field = np.stack([r["solution"] for r in cases])
    exact = np.stack([r["exact_u"] for r in cases])
    multiplier = np.array([r["multiplier"] for r in cases])
    x = cases[0]["x"]
    xs = np.stack(
        [
            np.column_stack(
                [np.tile(x, 2), np.repeat([0, 1], len(x)), np.broadcast_to(p, (2 * len(x), 5))]
            )
            for p in params
        ]
    )
    y = field.reshape(20, -1, 1)
    checks = {
        k: float(max(r[k] for r in cases))
        for k in ("stationarity", "complementarity", "energy_error")
    }
    checks["negative_slack"] = float(max(0, -min(r["slack"] for r in cases)))
    if max(checks.values()) > 1e-9:
        raise ValueError("native KKT failed")
    np.savez_compressed(
        out / "dataset.npz",
        params=params,
        x=x,
        field=field,
        exact=exact,
        multiplier=multiplier,
        coefficient=np.stack([r["coef"] for r in cases]),
        energy=np.array([r["energy"] for r in cases]),
        slack=np.array([r["slack"] for r in cases]),
    )
    (out / "study.json").write_text(json.dumps({"refinement": study(), "kkt": checks}, indent=2))
    tx = xs[:12].reshape(-1, 7)
    ty = y[:12].reshape(-1, 1)
    xm, xscl = tx.mean(0), np.maximum(tx.std(0), 1e-8)
    ym, yscl = ty.mean(0), np.maximum(ty.std(0), 1e-8)
    z = (tx - xm) / xscl
    ridge = np.linalg.solve(z.T @ z + np.eye(7), z.T @ ((ty - ym) / yscl))
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    net = nn.Sequential(nn.Linear(7, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    zx = torch.tensor(z, dtype=torch.float32)
    zy = torch.tensor((ty - ym) / yscl, dtype=torch.float32)
    for _ in range(80):
        for idx in torch.randperm(len(zx)).split(256):
            loss = (net(zx[idx]) - zy[idx]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    torch.save(
        dict(
            state_dict=net.state_dict(),
            xm=xm.tolist(),
            xs=xscl.tolist(),
            ym=ym.tolist(),
            ys=yscl.tolist(),
        ),
        out / "model.pt",
    )
    with torch.no_grad():
        p = (net(torch.tensor((xs - xm) / xscl, dtype=torch.float32)).numpy() * yscl + ym).reshape(
            field.shape
        )
    r = (((xs - xm) / xscl @ ridge) * yscl + ym).reshape(field.shape)
    radius = float(np.quantile(abs(p[12:16] - field[12:16]), 0.9))
    locked = slice(16, 20)

    def err(v):
        return float(np.sqrt(np.mean((v[locked] - field[locked]) ** 2)))

    errors = dict(model=err(p), ridge=err(r), independent_analytic=err(exact))
    coverage = float(np.mean(abs(p[locked] - field[locked]) <= radius))
    slack = p[locked, 1, -1] - p[locked, 0, -1] - params[locked, -1]
    fixed = float(np.abs(p[locked, :, 0]).max())
    gates = [
        SurrogateGateResult("native_KKT", True, max(checks.values()), 1e-9).to_dict(),
        SurrogateGateResult("beat_train_only_ridge", errors["model"] < errors["ridge"]).to_dict(),
        SurrogateGateResult(
            "beat_exact_math", errors["model"] <= errors["independent_analytic"]
        ).to_dict(),
        SurrogateGateResult(
            "constraint", bool(np.all(slack >= -1e-6)), float(slack.min()), -1e-6
        ).to_dict(),
        SurrogateGateResult("fixed_boundary", fixed < 1e-6, fixed, 1e-6).to_dict(),
        SurrogateGateResult("dev_empirical_coverage", coverage >= 0.85, coverage, 0.85).to_dict(),
        SurrogateGateResult("physical_validation", None, detail="Abstract math only").to_dict(),
    ]
    np.savez_compressed(
        out / "predictions.npz",
        predicted=p[locked],
        native=field[locked],
        ridge=r[locked],
        exact=exact[locked],
    )
    report = dict(
        groups=GROUPS,
        epochs=80,
        parameters=sum(t.numel() for t in net.parameters()),
        errors=errors,
        coverage=coverage,
        radius=radius,
        checks=checks,
        gates=gates,
        decision="REJECT" if any(g["passed"] is False for g in gates) else "REVIEW",
        hashes={
            name: hashlib.sha256((out / name).read_bytes()).hexdigest()
            for name in ("model.pt", "dataset.npz")
        },
        scope="Pure dimensionless quadratic constrained variational inequality; no operational or original preset equivalence.",
    )
    (out / "report.json").write_text(json.dumps(report, indent=2))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for i, ax in enumerate(axes.flat, 16):
        for j in (0, 1):
            ax.plot(x, field[i, j], label=f"native {j}")
            ax.plot(x, p[i, j], "--", label=f"model {j}")
        ax.set(title=f"Locked group {i}: dimensionless functions", xlabel="x", ylabel="u")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "abstract.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args().out)
