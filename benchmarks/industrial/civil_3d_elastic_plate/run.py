"""Independent low-load 3D elastic perforated-plate classroom verification."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

SEED = 21517
SPLIT = {
    "train": list(range(10)),
    "dev": list(range(10, 13)),
    "locked": list(range(13, 16)),
}
INPUTS = [
    "x_over_L",
    "y_over_W",
    "z_over_t",
    "L_m",
    "W_m",
    "t_m",
    "hole_d_m",
    "traction_Pa",
]
OUTPUTS = ["axial_stress_over_traction", "axial_displacement_over_nominal"]
E = 210e9


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def designs():
    rng = np.random.default_rng(SEED)
    return [
        {
            "L": float(rng.uniform(0.16, 0.22)),
            "W": float(rng.uniform(0.045, 0.055)),
            "t": float(rng.uniform(0.0035, 0.0045)),
            "d": float(rng.uniform(0.009, 0.011)),
            "sig": float(rng.uniform(5e4, 15e4)),
        }
        for _ in range(16)
    ]


def native(p, out, size, sample_seed=SEED):
    from pinneapple_simulation.external_solvers.calculix.frd import read_frd
    from pinneapple_simulation.external_solvers.calculix.runner import run_ccx
    from pinneapple_simulation.external_solvers.calculix.study import (
        FEModel,
        Material,
        Static,
        geo_plate_with_hole,
    )

    L, W, t, d, sig = (p[k] for k in ("L", "W", "t", "d", "sig"))
    if not (
        0.15 <= L <= 0.23
        and 0.04 <= W <= 0.06
        and 0.003 <= t <= 0.005
        and 0.008 <= d <= 0.012
        and 4e4 <= sig <= 2e5
    ):
        raise ValueError("Only low-load classroom coupon geometry and traction")
    out.mkdir(parents=True, exist_ok=False)
    exe = shutil.which("gmsh")
    if not exe:
        raise RuntimeError("gmsh unavailable")
    geo = out / "part.geo"
    geo.write_text(geo_plate_with_hole(L, W, t, d))
    mesh = out / "part.inp"
    with (out / "gmsh.log").open("w") as log:
        subprocess.run(
            [
                exe,
                str(geo.resolve()),
                "-3",
                "-order",
                "2",
                "-clmax",
                str(size),
                "-format",
                "inp",
                "-o",
                str(mesh.resolve()),
                "-setnumber",
                "Mesh.SaveAll",
                "0",
                "-optimize_ho",
                "-nt",
                "1",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=180,
        )
    m = FEModel._from_gmsh_inp(str(mesh), 2)
    m.material = Material("steel", E, 0.3, 7850.0)
    left = m.nodes_where(lambda X: X[:, 0] < -L / 2 + 1e-9)
    left_bot = m.nodes_where(lambda X: (X[:, 0] < -L / 2 + 1e-9) & (X[:, 2] < 1e-9))
    corner = m.nodes_where(
        lambda X: (
            (X[:, 0] < -L / 2 + 1e-9) & (abs(X[:, 1] + W / 2) < 1e-9) & (X[:, 2] < 1e-9)
        )
    )
    right = m.faces_where(lambda C: C[:, 0] > L / 2 - 1e-9)
    if not len(left) or not len(left_bot) or not len(corner) or not len(right[0]):
        raise ValueError("boundary sets missing")
    step = Static(fix=[(left, 1), (left_bot, 3), (corner, 2)], pressure=[(right, -sig)])
    (out / "job.inp").write_text(m.deck(step))
    write_json(
        out / "config.json",
        {**p, "size_m": size, "E_Pa": E, "nu": 0.3, "sample_seed": sample_seed},
    )
    run = run_ccx(str(out), "job", threads=1, timeout=180, backend="native")
    (out / "ccx.log").write_text(run.stdout)
    if (
        run.returncode != 0
        or "JOB FINISHED" not in run.stdout.upper()
        or "*ERROR" in run.stdout.upper()
    ):
        raise RuntimeError("native CalculiX failure")
    fr = read_frd(run.frd)
    order = np.argsort(fr.node_ids)
    if not np.array_equal(fr.node_ids[order], np.arange(1, len(m.nodes) + 1)):
        raise ValueError("native node numbering mismatch")
    u, s, strain, rf = [
        fr.field(k)[order, :w]
        for k, w in (("DISP", 3), ("STRESS", 6), ("TOSTRAIN", 6), ("FORC", 3))
    ]
    if not all(np.isfinite(a).all() for a in (u, s, strain, rf)):
        raise ValueError("nonfinite native result")
    X = m.nodes
    hole = np.flatnonzero(np.hypot(X[:, 0], X[:, 1]) < 0.51 * d)
    if not len(hole):
        raise ValueError("hole nodes missing")
    net = sig * W / (W - d)
    kt = float(s[hole, 0].max() / net)
    ref = 2 + (1 - d / W) ** 3
    applied = sig * W * t
    reaction = rf[left].sum(0)
    # Native force at support, independent nominal traction resultant.
    force_error = float(np.linalg.norm(reaction + [applied, 0, 0]) / applied)
    interior = (X[:, 0] > 0.3 * L) & (X[:, 0] < 0.4 * L)
    far_error = float(abs(s[interior, 0].mean() / sig - 1))
    result = {
        "nodes": len(X),
        "elements": len(m.elements),
        "element": m.element,
        "reaction_N": reaction.tolist(),
        "applied_N": applied,
        "force_error": force_error,
        "Kt_net": kt,
        "Kt_heywood": ref,
        "Kt_error": abs(kt / ref - 1),
        "far_field_error": far_error,
        "left_ux_error": float(abs(u[left, 0]).max()),
        "max_displacement_m": float(np.linalg.norm(u, axis=1).max()),
    }
    write_json(out / "metrics.json", result)
    rng = np.random.default_rng(sample_seed)
    pick = np.concatenate(
        [
            rng.choice(left, 48, replace=len(left) < 48),
            rng.choice(hole, 64, replace=len(hole) < 64),
            rng.choice(len(X), 400, replace=False),
        ]
    )
    feat = np.column_stack(
        [X[pick] / [L, W, t], np.broadcast_to([L, W, t, d, sig], (len(pick), 5))]
    )
    labels = np.column_stack([s[pick, 0] / sig, u[pick, 0] / (sig * L / E)])
    np.savez_compressed(
        out / "fields.npz",
        points_m=X,
        connectivity=m.elements,
        stress_Pa=s,
        displacement_m=u,
        strain=strain,
        reaction_N=rf,
        query_node_indices=pick,
        x=feat,
        y=labels,
    )
    return feat, labels, result


def generate(out):
    out.mkdir(parents=True, exist_ok=False)
    ds = designs()
    write_json(
        out / "plan.json", {"seed": SEED, "split": SPLIT, "cases": ds, "epochs": 80}
    )
    p = {"L": 0.2, "W": 0.05, "t": 0.004, "d": 0.01, "sig": 1e5}
    levels = [
        native(p, out / f"mesh_{i}", h)[2]
        for i, h in enumerate((0.004, 0.0025, 0.0018))
    ]
    delta = abs(levels[-1]["Kt_net"] / levels[-2]["Kt_net"] - 1)
    write_json(
        out / "study.json",
        {
            "levels": levels,
            "final_relative_change": delta,
            "criterion": 0.02,
            "reference_tolerance": 0.05,
        },
    )
    xx, yy = [], []
    for i, p in enumerate(ds):
        x, y, _ = native(p, out / f"case_{i:02d}", 0.004, SEED + i)
        xx.append(x)
        yy.append(y)
        print(f"native {i + 1}/16", flush=True)
    np.savez_compressed(out / "dataset.npz", x=xx, y=yy)


def fit(out):
    import torch
    from torch import nn

    from pinneapple_veriphysics.surrogate_gates import (
        SurrogateGateReport,
        SurrogateGateResult,
        relative_l2,
    )

    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    data = np.load(out / "dataset.npz")
    x, y = data["x"], data["y"]
    train = SPLIT["train"]
    mean, scale = (
        x[train].reshape(-1, 8).mean(0),
        x[train].reshape(-1, 8).std(0).clip(1e-9),
    )
    tx = torch.tensor((x - mean) / scale, dtype=torch.float32)
    ty = torch.tensor(y, dtype=torch.float32)
    model = nn.Sequential(
        nn.Linear(8, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 2)
    )
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    losses = []
    for _ in range(80):
        opt.zero_grad()
        loss = (model(tx[train]) - ty[train]).square().mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    torch.save(
        {
            "state_dict": model.state_dict(),
            "mean": mean.tolist(),
            "scale": scale.tolist(),
            "inputs": INPUTS,
            "outputs": OUTPUTS,
            "epochs": 80,
            "seed": SEED,
        },
        out / "model.pt",
    )
    with torch.no_grad():
        pred = model(tx).numpy()
    base = np.broadcast_to(y[train].reshape(-1, 2).mean(0), y.shape)
    idx = SPLIT["locked"]
    report = SurrogateGateReport(
        model="pointwise MLP",
        bundle_id="civil_elastic_plate_coupon",
        field="axial response",
    )

    def gate(name, value, tol):
        report.results.append(
            SurrogateGateResult(name, bool(value <= tol), float(value), float(tol))
        )

    metrics = {
        k: {
            name: {
                "model": relative_l2(pred[ids, :, j], y[ids, :, j]),
                "baseline": relative_l2(base[ids, :, j], y[ids, :, j]),
            }
            for j, name in enumerate(OUTPUTS)
        }
        for k, ids in SPLIT.items()
    }
    for name, v in metrics["locked"].items():
        gate(name + ".accuracy", v["model"], 0.10)
        gate(name + ".baseline", v["model"], v["baseline"])
    gate("predicted_left_axial_bc", float(np.max(abs(pred[idx, :48, 1]))), 0.02)
    study = json.loads((out / "study.json").read_text())
    gate("native_mesh_hole_peak", study["final_relative_change"], study["criterion"])
    gate(
        "native_fine_heywood",
        study["levels"][-1]["Kt_error"],
        study["reference_tolerance"],
    )
    for i in range(16):
        m = json.loads((out / f"case_{i:02d}" / "metrics.json").read_text())
        for name, tol in (
            ("force_error", 1e-4),
            ("Kt_error", 0.05),
            ("far_field_error", 0.05),
            ("left_ux_error", 1e-12),
        ):
            gate(f"native.{i}.{name}", m[name], tol)
    report.results.append(
        SurrogateGateResult(
            "full_surrogate_equilibrium",
            None,
            detail="Axial-only pointwise model lacks full stress tensor and reactions",
        )
    )
    report.results.append(
        SurrogateGateResult(
            "experimental_validation", None, detail="No measured coupon data"
        )
    )
    write_json(
        out / "report.json",
        {
            "status": "REJECT" if report.failed else "REVIEW",
            "metrics": metrics,
            "gates": [r.to_dict() for r in report.results],
            "split": SPLIT,
            "loss": losses,
            "epochs": 80,
            "parameters": sum(p.numel() for p in model.parameters()),
            "dataset_sha256": sha(out / "dataset.npz"),
            "model_sha256": sha(out / "model.pt"),
        },
    )
    np.savez_compressed(out / "predictions.npz", prediction=pred, baseline=base)
    render(out)


def render(out):
    import matplotlib.pyplot as plt

    case = SPLIT["locked"][0]
    d = np.load(out / f"case_{case:02d}" / "fields.npz")
    X = d["points_m"]
    pred = np.load(out / "predictions.npz")["prediction"][case]
    query = X[d["query_node_indices"]]
    fig = plt.figure(figsize=(12, 4), constrained_layout=True)
    for i, (pts, v, lab) in enumerate(
        (
            (X, d["stress_Pa"][:, 0] / 1e3, "Native axial stress (kPa)"),
            (query, pred[:, 0], "Locked MLP normalized axial stress"),
            (query, pred[:, 0] - d["y"][:, 0], "Locked normalized error"),
        )
    ):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        im = ax.scatter(*pts.T, c=v, s=2 if i == 0 else 5, cmap="viridis")
        ax.set_title(lab, fontsize=8)
        ax.set_box_aspect((4, 1, 0.3))
        fig.colorbar(im, ax=ax, shrink=0.6)
    fig.savefig(out / "plate.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--fit-existing", action="store_true")
    args = parser.parse_args()
    if not args.fit_existing:
        generate(args.out)
    if not args.generate_only:
        fit(args.out)


if __name__ == "__main__":
    main()
