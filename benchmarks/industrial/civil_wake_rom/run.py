"""Fixed circular-cylinder educational LBM snapshots and disjoint trajectory POD-ROM."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SEED = 22417
SPLIT = {"train": [0, 1, 2, 3, 4, 5], "dev": [6, 7], "locked": [8, 9]}
U0 = 0.1
RANKS = (4, 8, 12, 16)
START = 70
HORIZON = 12


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plans():
    rng = np.random.default_rng(SEED)
    return [
        {"Re": float(rng.uniform(65.0, 85.0)), "perturb_seed": int(SEED + i)}
        for i in range(10)
    ]


def macro_balance(rho, ux, mask, dt):
    """Approximate snapshot-level open-domain balance, not exact population boundary flux."""
    fluid = ~mask.copy()
    fluid[:, [0, -1]] = False
    mass = rho[:, fluid].sum(1, dtype=np.float64)
    inlet = (rho[:, 0, 1:-1] * ux[:, 0, 1:-1]).sum(1, dtype=np.float64)
    outlet = (rho[:, -1, 1:-1] * ux[:, -1, 1:-1]).sum(1, dtype=np.float64)
    expected = 0.5 * ((inlet - outlet)[1:] + (inlet - outlet)[:-1]) * dt
    residual = np.diff(mass) - expected
    denom = max(float(np.mean(abs(inlet)) * dt), 1e-12)
    return float(np.sqrt(np.mean(residual**2)) / denom)


def native(p, D, out, steps=None, save=None, pilot=False):
    import torch

    from pinneapple_simulation.numerical_solvers.lbm import (
        LBMSolver,
        _d2q9_tensors,
        _equilibrium_2d,
        cylinder_mask,
    )

    if not (65 <= p["Re"] <= 85 and D in (10, 12, 16, 20)):
        raise ValueError("Only fixed low-Re educational circular-body reference")
    nx, ny = 12 * D, 5 * D
    mask = cylinder_mask(nx, ny, 3 * D, ny / 2 + 0.5, D / 2)
    out.mkdir(parents=True, exist_ok=False)
    steps = steps or 500 * D
    save = save or 5 * D
    torch.set_num_threads(2)
    solver = LBMSolver(
        nx=nx, ny=ny, Re=p["Re"] * (ny - 2) / D, u_in=U0, obstacle_mask=mask, Cs=0.0
    )
    cx, cy, w, _ = _d2q9_tensors(torch.device("cpu"))
    rng = np.random.default_rng(p["perturb_seed"])
    # Small prescribed initial disturbance, not geometry/flow optimization. Pilot uses legacy zero disturbance.
    uy0 = (
        torch.zeros(nx, ny)
        if pilot
        else torch.tensor(rng.normal(0.0, 1e-5, (nx, ny)), dtype=torch.float32)
    )
    uy0[mask] = 0
    ux0 = torch.where(mask, 0.0, U0)
    f0 = _equilibrium_2d(torch.ones(nx, ny), ux0, uy0, cx, cy, w)
    with torch.no_grad():
        result = solver(f0, steps=steps, save_every=save)
    rho, ux, uy = [
        torch.stack(result.extras["trajectory_" + name]).numpy()
        for name in ("rho", "ux", "uy")
    ]
    mask = mask.numpy()
    initial = np.stack([np.ones((nx, ny), np.float32), ux0.numpy(), uy0.numpy()])
    np.savez_compressed(
        out / "snapshots.npz",
        rho=rho,
        ux=ux,
        uy=uy,
        mask=mask,
        initial=initial,
        final_populations=result.result.numpy(),
        x_over_D=np.arange(nx) / D,
        y_over_D=np.arange(ny) / D,
        step=np.arange(1, len(rho) + 1) * save,
    )
    finite = bool(
        np.isfinite(rho).all() and np.isfinite(ux).all() and np.isfinite(uy).all()
    )
    meta = {
        **p,
        "D_cells": D,
        "nx": nx,
        "ny": ny,
        "steps": steps,
        "save_every": save,
        "U_lattice": U0,
        "omega": solver.omega,
        "finite": finite,
        "pilot": pilot,
    }
    write_json(out / "config.json", meta)
    if not finite:
        return {**meta, "status": "nonfinite"}
    late = slice(len(rho) // 2, None)
    fluid = ~mask
    probe = uy[late, 5 * D, ny // 2]
    metric = {
        **meta,
        "status": "completed",
        "min_density": float(rho[:, fluid].min()),
        "late_density_max_deviation": float(np.max(abs(rho[late][:, fluid] - 1))),
        "late_macro_balance": macro_balance(rho[late], ux[late], mask, save),
        "late_probe_std_over_U": float(probe.std() / U0),
    }
    write_json(out / "metrics.json", metric)
    return metric


def generate(out):
    out.mkdir(parents=True, exist_ok=False)
    write_json(
        out / "plan.json",
        {
            "seed": SEED,
            "split": SPLIT,
            "cases": plans(),
            "ranks": RANKS,
            "start": START,
            "horizon": HORIZON,
            "basis_train_only": True,
        },
    )
    # Reproduce both preliminary feasibility pilots, including the nonfinite D=10 original-style run.
    pilot = [
        native(
            {"Re": 80.0, "perturb_seed": SEED}, D, out / f"pilot_{D}", 3000, 30, True
        )
        for D in (10, 12)
    ]
    nominal = {"Re": 80.0, "perturb_seed": SEED}
    meshes = [native(nominal, D, out / f"mesh_{D}") for D in (12, 16, 20)]
    stable = all(m["finite"] for m in meshes)
    delta = (
        None
        if not stable
        else abs(
            meshes[-1]["late_probe_std_over_U"] - meshes[-2]["late_probe_std_over_U"]
        )
        / max(meshes[-1]["late_probe_std_over_U"], 1e-12)
    )
    write_json(
        out / "study.json",
        {
            "pilot": pilot,
            "mesh": meshes,
            "probe_amplitude_relative_change": delta,
            "criterion": 0.15,
            "note": "matched nondimensional duration; amplitude sensitivity, not exact phase convergence",
        },
    )
    for i, p in enumerate(plans()):
        m = native(p, 12, out / f"case_{i:02d}")
        print(f"native {i + 1}/10: {m['status']}", flush=True)
    # Never silently discard a failed case or tune based on locked results.


def flatten(d):
    mask = d["mask"]
    fluid = ~mask
    return np.concatenate(
        [
            (d["rho"][:, fluid] - 1) / 0.1,
            d["ux"][:, fluid] / U0,
            d["uy"][:, fluid] / U0,
        ],
        axis=1,
    )


def reconstruct(z, mask):
    n = int((~mask).sum())
    rho = np.ones((len(z), *mask.shape), np.float64)
    ux = np.zeros_like(rho)
    uy = np.zeros_like(rho)
    rho[:, ~mask] = 1 + 0.1 * z[:, :n]
    ux[:, ~mask] = U0 * z[:, n : 2 * n]
    uy[:, ~mask] = U0 * z[:, 2 * n :]
    return rho, ux, uy


def model_rollout(x0, mean, basis, A, b, n):
    a = (x0 - mean) @ basis
    v = [a.copy()]
    for _ in range(n):
        a = a @ A + b
        v.append(a.copy())
    return np.asarray(v) @ basis.T + mean


def fit(out):
    from pinneapple_veriphysics.surrogate_gates import (
        SurrogateGateReport,
        SurrogateGateResult,
    )

    plan = json.loads((out / "plan.json").read_text())
    if plan["split"] != SPLIT or plan["cases"] != plans() or plan["ranks"] != list(RANKS):
        raise ValueError("frozen plan mismatch")
    arrays = [np.load(out / f"case_{i:02d}" / "snapshots.npz") for i in range(10)]
    report = SurrogateGateReport(
        model="train-only POD affine ROM",
        bundle_id="civil_fixed_wake",
        field="density and velocity",
    )

    def gate(name, value, tol):
        report.results.append(
            SurrogateGateResult(name, bool(value <= tol), float(value), float(tol))
        )

    for i, d in enumerate(arrays):
        finite = all(np.isfinite(d[k]).all() for k in ("rho", "ux", "uy"))
        gate(f"native.{i}.finite", 0.0 if finite else 1.0, 0.0)
        if not finite:
            write_json(
                out / "report.json",
                {
                    "status": "REJECT",
                    "reason": "failed native case retained, no model fitted",
                    "gates": [r.to_dict() for r in report.results],
                    "model": None,
                },
            )
            return
    mask = arrays[0]["mask"]
    if not all(np.array_equal(d["mask"], mask) for d in arrays):
        raise ValueError("ROM coordinate mismatch")
    X = np.asarray([flatten(d) for d in arrays], dtype=np.float32)
    train = X[SPLIT["train"], 40:]
    Y = train.reshape(-1, X.shape[-1])
    mean = Y.mean(0, dtype=np.float64)
    Y = Y - mean
    _, sv, Vt = np.linalg.svd(Y, full_matrices=False)
    candidates = []
    for rank in RANKS:
        basis = Vt[:rank].T
        z = (train - mean) @ basis
        L = z[:, :-1].reshape(-1, rank)
        R = z[:, 1:].reshape(-1, rank)
        L = np.column_stack([L, np.ones(len(L))])
        reg = np.eye(rank + 1) * 1e-5
        reg[-1, -1] = 0.0
        theta = np.linalg.solve(L.T @ L + reg, L.T @ R)
        A, b = theta[:-1], theta[-1]
        errs = []
        for i in SPLIT["dev"]:
            true = X[i, START : START + HORIZON + 1]
            pred = model_rollout(true[0], mean, basis, A, b, HORIZON)
            errs.append(
                float(
                    np.linalg.norm(pred[1:] - true[1:])
                    / max(np.linalg.norm(true[1:] - mean), 1e-12)
                )
            )
        score = float(np.mean(errs))
        candidates.append((score, rank, A, b))
    score, rank, A, b = min(candidates, key=lambda z: z[0])
    basis = Vt[:rank].T
    np.savez_compressed(
        out / "rom.npz", mean=mean, basis=basis, A=A, b=b, sv=sv, rank=rank, mask=mask
    )
    metrics = {}
    preds = []
    for i in SPLIT["locked"]:
        true = X[i, START : START + HORIZON + 1]
        pred = model_rollout(true[0], mean, basis, A, b, HORIZON)
        pers = np.broadcast_to(true[0], true.shape)
        den = max(np.linalg.norm(true[1:] - mean), 1e-12)
        err = float(np.linalg.norm(pred[1:] - true[1:]) / den)
        baseline = float(np.linalg.norm(pers[1:] - true[1:]) / den)
        gate(f"locked.{i}.forecast_accuracy", err, 0.25)
        gate(f"locked.{i}.beats_persistence", err, baseline)
        rho, ux, _uy = reconstruct(pred, mask)
        gate(f"locked.{i}.density_positivity", float(max(0.0, -rho.min())), 0.0)
        gate(f"locked.{i}.macro_balance", macro_balance(rho, ux, mask, 5 * 12), 0.10)
        metrics[str(i)] = {
            "forecast_relative_fluctuation": err,
            "persistence": baseline,
        }
        preds.append(pred)
    for i, _d in enumerate(arrays):
        r = json.loads((out / f"case_{i:02d}" / "metrics.json").read_text())
        gate(f"native.{i}.macro_balance", r["late_macro_balance"], 0.10)
        gate(f"native.{i}.density_deviation", r["late_density_max_deviation"], 0.10)
    study = json.loads((out / "study.json").read_text())
    if study["probe_amplitude_relative_change"] is None:
        report.results.append(
            SurrogateGateResult(
                "mesh_probe_amplitude", None, detail="failed native mesh retained"
            )
        )
        gate("mesh_native_finite", 1.0, 0.0)
    else:
        gate(
            "mesh_probe_amplitude",
            study["probe_amplitude_relative_change"],
            study["criterion"],
        )
    report.results.append(
        SurrogateGateResult(
            "exact_open_population_balance",
            None,
            detail="Only approximate snapshot macroscopic flux check; no boundary population ledger",
        )
    )
    report.results.append(
        SurrogateGateResult(
            "experimental_validation", None, detail="No measured water flow"
        )
    )
    np.savez_compressed(
        out / "locked_predictions.npz",
        prediction=preds,
        true=X[SPLIT["locked"], START : START + HORIZON + 1],
    )
    write_json(
        out / "report.json",
        {
            "status": "REJECT" if report.failed else "REVIEW",
            "metrics": metrics,
            "rank_candidates": [{"dev_error": v[0], "rank": v[1]} for v in candidates],
            "selected_rank": rank,
            "selected_dev_error": score,
            "split": SPLIT,
            "basis_train_only": True,
            "model_sha256": sha(out / "rom.npz"),
            "plan_sha256": sha(out / "plan.json"),
            "snapshot_sha256": [
                sha(out / f"case_{i:02d}" / "snapshots.npz") for i in range(10)
            ],
            "gates": [r.to_dict() for r in report.results],
        },
    )
    render(out)


def render(out):
    import matplotlib.pyplot as plt

    a = np.load(out / "locked_predictions.npz")
    p = np.load(out / "rom.npz")
    mask = p["mask"]
    _, _, true = reconstruct(a["true"][0], mask)
    _, _, pred = reconstruct(a["prediction"][0], mask)
    fig, ax = plt.subplots(1, 3, figsize=(11, 4), constrained_layout=True)
    for k, v, lab in zip(
        ax,
        (true[-1], pred[-1], pred[-1] - true[-1]),
        ("Native locked", "POD-ROM locked", "Error"),
        strict=True,
    ):
        im = k.imshow(np.ma.array(v.T, mask=mask.T), origin="lower", cmap="coolwarm")
        k.set_title(lab)
        fig.colorbar(im, ax=k, shrink=0.6)
    fig.savefig(out / "wake_rom.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--fit-existing", action="store_true")
    args = parser.parse_args()
    if not args.fit_existing:
        generate(args.out)
    if not args.generate_only:
        fit(args.out)
