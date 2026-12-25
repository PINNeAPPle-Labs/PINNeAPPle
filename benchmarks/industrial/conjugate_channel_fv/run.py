"""Independent reduced civil conjugate channel finite-volume reference.

Bulk advection prescribed by thermal capacity rate, not a momentum solver.
No physical device geometry, pressure or OpenFOAM equivalence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import solve_bvp
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from torch import nn

from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult

SEED = 23817
GROUPS = {
    "train": list(range(12)),
    "dev": list(range(12, 16)),
    "locked": list(range(16, 20)),
}


def native(p, n=64):
    L, C, H, K, q, variation = np.asarray(p, dtype=float)
    if min(L, C, H, K, q) <= 0 or abs(variation) >= 1 or n < 4:
        raise ValueError("outside positive prescribed thermal parameters")
    h = L / n
    faces = np.linspace(0, L, n + 1)
    centers = (faces[:-1] + faces[1:]) / 2
    # Exact integrated positive heater over each cell.
    source = q * (h + variation * L / np.pi * np.diff(np.sin(np.pi * faces / L)))
    A = lil_matrix((2 * n, 2 * n))
    b = np.r_[source, np.zeros(n)]
    alpha = H * h
    conduct = K / h
    for i in range(n):
        A[i, i] = alpha
        if i:
            A[i, i] += conduct
            A[i, i - 1] -= conduct
            A[i, n + i - 1] -= alpha / 2
        if i + 1 < n:
            A[i, i] += conduct
            A[i, i + 1] -= conduct
        A[i, n + i] -= alpha / 2
        A[n + i, i] = -alpha
        A[n + i, n + i] = C + alpha / 2
        if i:
            A[n + i, n + i - 1] = -C + alpha / 2
    sol = spsolve(A.tocsc(), b)
    wall = sol[:n]
    fluid = np.r_[0, sol[n:]]
    interface = alpha * (wall - 0.5 * (fluid[:-1] + fluid[1:]))
    wall_flux = np.r_[0, -conduct * np.diff(wall), 0]
    wall_error = np.diff(wall_flux) + interface - source
    fluid_error = C * np.diff(fluid) - interface
    total = float(source.sum())
    return {
        "params": np.asarray(p),
        "faces": faces,
        "centers": centers,
        "wall": wall,
        "fluid": fluid,
        "heater_W": source,
        "interface_W": interface,
        "wall_flux_W": wall_flux,
        "wall_residual": float(abs(wall_error).sum() / total),
        "fluid_residual": float(abs(fluid_error).sum() / total),
        "global_residual": float(abs(C * fluid[-1] - total) / total),
    }


def independent(p, centers, faces):
    """High-accuracy BVP in fluid/wall excess temperature and axial wall heat flux."""
    L, C, H, K, q, variation = np.asarray(p, dtype=float)

    def fun(x, Y):
        fluid, wall, flux = Y
        exchange = H * (wall - fluid)
        return np.stack(
            [
                exchange / C,
                -flux / K,
                q * (1 + variation * np.cos(np.pi * x / L)) - exchange,
            ]
        )

    def bc(a, b):
        return np.array([a[0], a[2], b[2]])

    x = np.linspace(0, L, 80)
    guess = np.stack([q * x / C, q * x / C + q / H, np.zeros_like(x)])
    result = solve_bvp(fun, bc, x, guess, tol=1e-10, max_nodes=20000)
    if not result.success:
        raise RuntimeError("independent BVP failed")
    return result.sol(centers)[1], result.sol(faces)[0]


def study():
    p = [1, 41.8, 50, 2, 1000, 0]
    rows = []
    for n in (16, 32, 64, 128, 256):
        r = native(p, n)
        w, f = independent(p, r["centers"], r["faces"])
        rows.append(
            {
                "n": n,
                "wall_rmse_K": float(np.sqrt(np.mean((r["wall"] - w) ** 2))),
                "fluid_rmse_K": float(np.sqrt(np.mean((r["fluid"] - f) ** 2))),
                "global_residual": r["global_residual"],
            }
        )
    # Actual original API default and a separate comparison to its own exact mathematical control.
    from pinneapple_simulation.multiphysics.workflow import multiphysics_workflow

    original = multiphysics_workflow(case="conjugate_channel")
    return {"grid": rows, "original": original}


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "dataset.npz").exists():
        raise FileExistsError("refuse overwrite")
    rng = np.random.default_rng(SEED)
    params = rng.uniform(
        [0.7, 30, 35, 1.0, 300, -0.5], [1.2, 60, 65, 3.0, 900, 0.5], (20, 6)
    )
    rows = [native(p) for p in params]
    refs = [
        independent(p, r["centers"], r["faces"])
        for p, r in zip(params, rows, strict=True)
    ]
    checks = {
        k: float(max(r[k] for r in rows))
        for k in ("wall_residual", "fluid_residual", "global_residual")
    }
    if max(checks.values()) > 1e-10:
        raise ValueError("native conservative reference failed")
    wall = np.stack([r["wall"] for r in rows])
    fluid = np.stack([r["fluid"][1:] for r in rows])
    truth = np.stack([np.column_stack([w, f[1:]]) for w, f in refs])
    y = np.stack([wall, fluid], axis=2)
    x = np.stack(
        [
            np.column_stack(
                [r["centers"] / p[0], np.broadcast_to(p, (len(r["centers"]), 6))]
            )
            for p, r in zip(params, rows, strict=True)
        ]
    )
    np.savez_compressed(
        out / "dataset.npz",
        params=params,
        centers=np.stack([r["centers"] for r in rows]),
        faces=np.stack([r["faces"] for r in rows]),
        native=y,
        exact=truth,
        heater_W=np.stack([r["heater_W"] for r in rows]),
        interface_W=np.stack([r["interface_W"] for r in rows]),
        wall_flux_W=np.stack([r["wall_flux_W"] for r in rows]),
    )
    (out / "study.json").write_text(json.dumps(study(), indent=2))
    tx = x[:12].reshape(-1, 7)
    ty = y[:12].reshape(-1, 2)
    xm, xs = tx.mean(0), np.maximum(tx.std(0), 1e-8)
    ym, ys = ty.mean(0), np.maximum(ty.std(0), 1e-8)
    z = (tx - xm) / xs
    ridge = np.linalg.solve(z.T @ z + np.eye(7), z.T @ ((ty - ym) / ys))
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    net = nn.Sequential(
        nn.Linear(7, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 2)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    zx = torch.tensor(z, dtype=torch.float32)
    zy = torch.tensor((ty - ym) / ys, dtype=torch.float32)
    for _ in range(80):
        for idx in torch.randperm(len(zx)).split(128):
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
        pred = net(torch.tensor((x - xm) / xs, dtype=torch.float32)).numpy() * ys + ym
    base = ((x - xm) / xs @ ridge) * ys + ym
    locked = slice(16, 20)

    def error(a):
        return np.sqrt(np.mean((a[locked] - y[locked]) ** 2, axis=(0, 1))).tolist()

    errs = {"model": error(pred), "ridge": error(base), "independent": error(truth)}
    radius = np.quantile(abs(pred[12:16] - y[12:16]), 0.9, axis=(0, 1))
    coverage = np.mean(abs(pred[locked] - y[locked]) <= radius, axis=(0, 1))
    heat = np.array([p[0] * p[4] for p in params])
    balance = float(
        np.max(
            abs(pred[locked, -1, 1] * params[locked, 1] - heat[locked]) / heat[locked]
        )
    )
    gates = [
        SurrogateGateResult(
            "native_energy", True, max(checks.values()), 1e-10
        ).to_dict(),
        SurrogateGateResult(
            "all_targets_beat_ridge",
            bool(np.all(np.array(errs["model"]) < errs["ridge"])),
        ).to_dict(),
        SurrogateGateResult("global_energy", balance < 0.01, balance, 0.01).to_dict(),
        SurrogateGateResult(
            "nonnegative_excess", bool(np.all(pred[locked] >= 0))
        ).to_dict(),
        SurrogateGateResult("coverage", bool(np.all(coverage >= 0.85))).to_dict(),
        SurrogateGateResult(
            "physical_validation",
            None,
            detail="Reduced prescribed coupling, not actual CFD",
        ).to_dict(),
    ]
    np.savez_compressed(
        out / "predictions.npz",
        model=pred[locked],
        native=y[locked],
        ridge=base[locked],
        exact=truth[locked],
    )
    report = {
        "groups": GROUPS,
        "epochs": 80,
        "parameters": sum(t.numel() for t in net.parameters()),
        "errors_K": errs,
        "checks": checks,
        "coverage": coverage.tolist(),
        "model_max_global_balance": balance,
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

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for j, label in enumerate(("Wall excess (K)", "Fluid outlet-face excess (K)")):
        axes[j].plot(x[16, :, 0], y[16, :, j], label="native")
        axes[j].plot(x[16, :, 0], pred[16, :, j], "--", label="surrogate")
        axes[j].plot(x[16, :, 0], truth[16, :, j], ":", label="independent BVP")
        axes[j].set(xlabel="Normalized axial cell location", ylabel=label)
        axes[j].legend()
    fig.tight_layout()
    fig.savefig(out / "channel.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    run(p.parse_args().out)
