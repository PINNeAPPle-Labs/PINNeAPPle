"""Separate dimensionless passive-dye mixing in a closed square.

Prescribed divergence-free classroom flow, not a helical mixer or fluid
momentum/pressure solution. No process chemistry, device performance or
legacy Kenics validation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult

SEED = 22117
GROUPS = {
    "train": list(range(12)),
    "dev": list(range(12, 16)),
    "locked": list(range(16, 20)),
}


def solve(params, n=32, step_scale=1, duration=1.0):
    amp, diffusion, frequency, initial = np.asarray(params, dtype=float)
    if (
        min(diffusion, frequency, step_scale, duration) <= 0
        or amp < 0
        or not 0 <= initial <= 1
        or n < 4
    ):
        raise ValueError("outside prescribed scalar domain")
    dx = 1 / n
    x = (np.arange(n) + 0.5) * dx
    v = np.linspace(0, 1, n + 1)
    xx, yy = np.meshgrid(v, v, indexing="ij")
    psi1 = np.sin(np.pi * xx) * np.sin(np.pi * yy)
    psi2 = np.sin(2 * np.pi * xx) * np.sin(np.pi * yy)
    for psi in (psi1, psi2):
        psi[[0, -1], :] = 0
        psi[:, [0, -1]] = 0
    ux1 = np.diff(psi1, axis=1) / dx
    uy1 = -np.diff(psi1, axis=0) / dx
    ux2 = np.diff(psi2, axis=1) / dx
    uy2 = -np.diff(psi2, axis=0) / dx
    u_bound = amp * max(
        abs(ux1).max() + abs(ux2).max(), abs(uy1).max() + abs(uy2).max()
    )
    dt_limit = 0.8 / (2 * u_bound / dx + 4 * diffusion / dx**2)
    steps = int(np.ceil(duration / (dt_limit * step_scale)))
    dt = duration / steps
    if dt > dt_limit * (1 + 1e-12):
        raise ValueError("CFL violation")
    X, Y = np.meshgrid(x, x, indexing="ij")
    c = 0.5 + 0.4 * (initial * np.cos(np.pi * X) + (1 - initial) * np.cos(np.pi * Y))
    c0 = c.copy()
    mass0 = c.mean()
    variance0 = c.var()
    variance_prev = variance0
    max_mass = max_div = max_increase = 0.0
    fx = np.zeros((n + 1, n))
    fy = np.zeros((n, n + 1))
    for i in range(steps):
        t = (i + 0.5) * dt
        weight = 0.5 * (1 + np.cos(2 * np.pi * frequency * t))
        ux = amp * (weight * ux1 + (1 - weight) * ux2)
        uy = amp * (weight * uy1 + (1 - weight) * uy2)
        div = (np.diff(ux, axis=0) + np.diff(uy, axis=1)) / dx
        max_div = max(max_div, float(abs(div).max()))
        a = ux[1:-1]
        b = uy[:, 1:-1]
        fx[1:-1] = (
            np.maximum(a, 0) * c[:-1]
            + np.minimum(a, 0) * c[1:]
            - diffusion * np.diff(c, axis=0) / dx
        )
        fy[:, 1:-1] = (
            np.maximum(b, 0) * c[:, :-1]
            + np.minimum(b, 0) * c[:, 1:]
            - diffusion * np.diff(c, axis=1) / dx
        )
        c -= dt / dx * (np.diff(fx, axis=0) + np.diff(fy, axis=1))
        max_mass = max(max_mass, float(abs(c.mean() - mass0)))
        var = float(c.var())
        max_increase = max(max_increase, var - variance_prev)
        variance_prev = var
    return {
        "params": np.asarray(params),
        "x": x,
        "initial": c0,
        "final": c,
        "steps": steps,
        "dt": dt,
        "mass_error": max_mass,
        "div_error": max_div,
        "variance_increase": max_increase,
        "mix_index": 1 - np.sqrt(c.var() / variance0),
        "minimum": float(c.min()),
        "maximum": float(c.max()),
    }


def study():
    # No-stir cosine Neumann eigenfunction, independent continuum diffusion.
    diffusion = 0.02
    rows = []
    for n in (16, 32, 64, 128):
        r = solve([0, diffusion, 1, 0.7], n)
        truth = 0.5 + (r["initial"] - 0.5) * np.exp(-(np.pi**2) * diffusion)
        rows.append(
            {"n": n, "rmse": float(np.sqrt(np.mean((r["final"] - truth) ** 2)))}
        )
    params = [0.12, 0.008, 1.2, 0.6]
    spatial = [
        {"n": n, "mix": solve(params, n)["mix_index"]} for n in (16, 32, 64, 128)
    ]
    temporal = [
        {"scale": s, "mix": solve(params, 64, s)["mix_index"]} for s in (1, 0.5, 0.25)
    ]
    return {"diffusion_control": rows, "spatial": spatial, "temporal": temporal}


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "dataset.npz").exists():
        raise FileExistsError("refuse overwrite")
    rng = np.random.default_rng(SEED)
    params = rng.uniform([0.04, 0.004, 0.7, 0.15], [0.16, 0.018, 1.6, 0.85], (20, 4))
    native = [solve(p) for p in params]
    base = [solve([0, *p[1:]]) for p in params]
    checks = {
        k: float(max(d[k] for d in native))
        for k in ("mass_error", "div_error", "variance_increase")
    }
    if max(checks.values()) > 1e-10 or any(
        d["minimum"] < 0 or d["maximum"] > 1 for d in native
    ):
        raise ValueError("native scalar conservation failed")
    x = native[0]["x"]
    fields = np.stack([d["final"] for d in native])
    initial = np.stack([d["initial"] for d in native])
    baselines = np.stack([d["final"] for d in base])
    np.savez_compressed(
        out / "dataset.npz",
        params=params,
        x=x,
        initial=initial,
        field=fields,
        no_stir=baselines,
        steps=np.array([d["steps"] for d in native]),
        dt=np.array([d["dt"] for d in native]),
        mix_index=np.array([d["mix_index"] for d in native]),
        no_stir_mix=np.array([d["mix_index"] for d in base]),
    )
    (out / "study.json").write_text(json.dumps(study(), indent=2))
    X, Y = np.meshgrid(x, x, indexing="ij")
    feat = np.stack(
        [
            np.column_stack(
                [X.ravel(), Y.ravel(), np.broadcast_to(p, (len(x) ** 2, 4))]
            )
            for p in params
        ]
    )
    target = fields.reshape(20, -1, 1)
    tx = feat[:12, ::4].reshape(-1, 6)
    ty = target[:12, ::4].reshape(-1, 1)
    xm, xs = tx.mean(0), np.maximum(tx.std(0), 1e-8)
    ym, ys = ty.mean(0), np.maximum(ty.std(0), 1e-8)
    z = (tx - xm) / xs
    ridge = np.linalg.solve(z.T @ z + np.eye(6), z.T @ ((ty - ym) / ys))
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    net = nn.Sequential(
        nn.Linear(6, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    zx = torch.tensor(z, dtype=torch.float32)
    zy = torch.tensor((ty - ym) / ys, dtype=torch.float32)
    for _ in range(80):
        for idx in torch.randperm(len(zx)).split(256):
            loss = (net(zx[idx]) - zy[idx]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    torch.save(
        {
            "state_dict": net.state_dict(),
            "xm": xm.tolist(),
            "xs": xs.tolist(),
            "ym": ym.tolist(),
            "ys": ys.tolist(),
        },
        out / "model.pt",
    )
    with torch.no_grad():
        prediction = (
            net(torch.tensor((feat - xm) / xs, dtype=torch.float32)).numpy() * ys + ym
        ).reshape(fields.shape)
    r = (((feat - xm) / xs @ ridge) * ys + ym).reshape(fields.shape)
    locked = slice(16, 20)

    def err(v):
        return float(np.sqrt(np.mean((v[locked] - fields[locked]) ** 2)))

    errors = {"model": err(prediction), "ridge": err(r), "no_stir": err(baselines)}
    radius = float(np.quantile(abs(prediction[12:16] - fields[12:16]), 0.9))
    coverage = float(np.mean(abs(prediction[locked] - fields[locked]) <= radius))
    mass = float(np.max(abs(prediction[locked].mean((1, 2)) - 0.5)))
    gates = [
        SurrogateGateResult(
            "native_scalar_balance", True, max(checks.values()), 1e-10
        ).to_dict(),
        SurrogateGateResult(
            "beat_train_only_ridge", errors["model"] < errors["ridge"]
        ).to_dict(),
        SurrogateGateResult(
            "bounds",
            bool(np.all((prediction[locked] >= 0) & (prediction[locked] <= 1))),
        ).to_dict(),
        SurrogateGateResult("model_mass", mass < 0.001, mass, 0.001).to_dict(),
        SurrogateGateResult("coverage", coverage >= 0.85, coverage, 0.85).to_dict(),
        SurrogateGateResult(
            "experimental_validation",
            None,
            detail="No solved momentum or actual mixer geometry",
        ).to_dict(),
    ]
    np.savez_compressed(
        out / "predictions.npz",
        native=fields[locked],
        model=prediction[locked],
        ridge=r[locked],
    )
    report = {
        "groups": GROUPS,
        "epochs": 80,
        "parameters": sum(p.numel() for p in net.parameters()),
        "errors": errors,
        "mass": mass,
        "coverage": coverage,
        "checks": checks,
        "gates": gates,
        "decision": "REJECT" if any(g["passed"] is False for g in gates) else "REVIEW",
        "hashes": {
            k: hashlib.sha256((out / k).read_bytes()).hexdigest()
            for k in ("dataset.npz", "model.pt")
        },
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
    for ax, val, title in zip(
        axes,
        (initial[16], baselines[16], fields[16], prediction[16]),
        ("Initial", "Diffusion only", "Native stirred scalar", "Surrogate"),
        strict=True,
    ):
        im = ax.imshow(val.T, origin="lower", extent=[0, 1, 0, 1], vmin=0, vmax=1)
        ax.set_title(title)
    fig.colorbar(im, ax=axes, shrink=0.7)
    fig.savefig(out / "scalar.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    run(p.parse_args().out)
