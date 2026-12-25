"""Low-temperature civil bonded-layer coupon: native steady heat and static elasticity."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SEED = 23717
SPLIT = {
    "train": list(range(10)),
    "dev": list(range(10, 13)),
    "locked": list(range(13, 16)),
}
TREF = 293.15
E = np.array([200e9, 100e9])
ALPHA = np.array([12e-6, 19e-6])
K = np.array([50.0, 110.0])
INPUTS = [
    "x_over_L",
    "y_over_W",
    "z_over_h",
    "L_m",
    "W_m",
    "t1_m",
    "t2_m",
    "bottom_rise_K",
    "top_rise_K",
]
OUTPUTS = ["temperature_rise_over_20K", "vertical_displacement_over_0p01L"]


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def designs():
    rng = np.random.default_rng(SEED)
    return [
        {
            "L": float(rng.uniform(0.04, 0.055)),
            "W": float(rng.uniform(0.0035, 0.0045)),
            "t1": float(rng.uniform(0.0004, 0.0006)),
            "t2": float(rng.uniform(0.0004, 0.0006)),
            "bottom": float(rng.uniform(5, 12)),
            "top": float(rng.uniform(13, 20)),
        }
        for _ in range(16)
    ]


def analytical(p, z):
    # Independent constant-flux piecewise analytical temperature and integrated free laminate force/moment.
    t1, t2 = p["t1"], p["t2"]
    f = (p["top"] - p["bottom"]) / (t1 / K[0] + t2 / K[1])

    def temp(zz):
        return (
            TREF
            + p["bottom"]
            + f * (np.minimum(zz, t1) / K[0] + np.maximum(zz - t1, 0) / K[1])
        )

    S = np.zeros((2, 2))
    F = np.zeros(2)
    q, w = np.polynomial.legendre.leggauss(3)
    for i, (a, b) in enumerate(((0.0, t1), (t1, t1 + t2))):
        zz = (a + b) / 2 + (b - a) / 2 * q
        ww = w * (b - a) / 2
        B = np.column_stack([np.ones_like(zz), zz])
        S += (B.T * (E[i] * ww)) @ B
        F += B.T @ (E[i] * ALPHA[i] * ww * (temp(zz) - TREF))
    eps, kap = np.linalg.solve(S, F)
    return temp(np.asarray(z)), float(f), float(eps), float(kap)


def shape_curvature(X, U, L):
    xx = np.unique(X[:, 0])
    w = np.array([U[np.isclose(X[:, 0], v, atol=1e-13, rtol=0)].mean() for v in xx])
    mid = (xx >= 0.2 * L) & (xx <= 0.8 * L)
    if mid.sum() < 3:
        raise ValueError("insufficient independent interior sections")
    return float(-2 * np.polyfit(xx[mid], w[mid], 2)[0])


def native(p, out, mesh):
    from pinneapple_simulation.external_solvers.calculix.frd import read_frd
    from pinneapple_simulation.external_solvers.calculix.runner import run_ccx
    from pinneapple_simulation.numerical_solvers.solid_fem import box_mesh

    L, W, t1, t2 = (p[k] for k in ("L", "W", "t1", "t2"))
    h = t1 + t2
    if not (
        0.035 <= L <= 0.06
        and 0.003 <= W <= 0.005
        and 0.00035 <= t1 <= 0.00065
        and 0.00035 <= t2 <= 0.00065
        and 0 <= p["bottom"] <= p["top"] <= 20.0
    ):
        raise ValueError("Only bounded low-temperature laboratory coupon")
    out.mkdir(parents=True, exist_ok=False)
    nx, ny, nz = mesh
    m = box_mesh(L, W, h, nx, ny, 2 * nz, origin=(0.0, 0.0, h / 2))
    X = m.nodes.copy()
    conn = m.elements
    # Match nodes at actual material interface, two conforming layers.
    q = X[:, 2] / h
    X[:, 2] = np.where(q <= 0.5, 2 * q * t1, t1 + (2 * q - 1) * t2)
    bottom = np.flatnonzero(np.isclose(X[:, 2], 0, atol=1e-12))
    top = np.flatnonzero(np.isclose(X[:, 2], h, atol=1e-12))
    root = np.flatnonzero(np.isclose(X[:, 0], 0, atol=1e-12))
    lower = np.mean(X[conn, 2], axis=1) < t1
    base = ["*NODE, NSET=NALL"] + [
        f"{i + 1}, {x:.12g}, {y:.12g}, {z:.12g}" for i, (x, y, z) in enumerate(X)
    ]

    def deck(typ, thermal):
        lines = base.copy()
        for i, mask in enumerate((lower, ~lower)):
            lines += [f"*ELEMENT, TYPE={typ}, ELSET=L{i}"]
            lines += [
                str(j + 1) + ", " + ", ".join(str(int(k) + 1) for k in conn[j])
                for j in np.flatnonzero(mask)
            ]
            lines += [f"*MATERIAL, NAME=M{i}"]
            if thermal:
                lines += ["*CONDUCTIVITY", str(K[i])]
            else:
                lines += [
                    "*ELASTIC",
                    f"{E[i]}, .3",
                    "*EXPANSION, ZERO=293.15",
                    str(ALPHA[i]),
                ]
            lines += [f"*SOLID SECTION, ELSET=L{i}, MATERIAL=M{i}"]
        return lines

    def run(job, lines):
        (out / f"{job}.inp").write_text("\n".join(lines) + "\n")
        r = run_ccx(str(out), job, threads=1, timeout=90, backend="native")
        (out / f"{job}.log").write_text(r.stdout)
        if (
            r.returncode != 0
            or "JOB FINISHED" not in r.stdout.upper()
            or "*ERROR" in r.stdout.upper()
        ):
            raise RuntimeError(f"native {job} failed")
        fr = read_frd(r.frd)
        order = np.argsort(fr.node_ids)
        if not np.array_equal(fr.node_ids[order], np.arange(1, len(X) + 1)):
            raise ValueError("native node mismatch")
        return fr, order

    heat = deck("DC3D8", True) + [
        "*STEP",
        "*HEAT TRANSFER, STEADY STATE",
        "1,1",
        "*BOUNDARY",
    ]
    heat += [f"{i + 1},11,11,{TREF + p['bottom']:.12g}" for i in bottom]
    heat += [f"{i + 1},11,11,{TREF + p['top']:.12g}" for i in top]
    heat += ["*NODE FILE", "NT,RFL", "*END STEP"]
    fr, order = run("heat", heat)
    T = fr.field("NDTEMP")[order, 0]
    rfheat = fr.field("RFL")[order, 0]
    mech = deck("C3D8I", False) + [
        "*INITIAL CONDITIONS, TYPE=TEMPERATURE",
        "NALL,293.15",
        "*BOUNDARY",
    ]
    mech += [f"{i + 1},1,3" for i in root] + ["*STEP", "*STATIC", "*TEMPERATURE"]
    mech += [f"{i + 1},{v:.12g}" for i, v in enumerate(T)]
    mech += ["*NODE FILE", "U,RF", "*EL FILE", "S,E", "*END STEP"]
    fr, order = run("mech", mech)
    u, s, strain, rf = [
        fr.field(k)[order, :w]
        for k, w in (("DISP", 3), ("STRESS", 6), ("TOSTRAIN", 6), ("FORC", 3))
    ]
    if not all(np.isfinite(a).all() for a in (T, rfheat, u, s, strain, rf)):
        raise ValueError("nonfinite native result")
    tr, flux, _eps, kap = analytical(p, X[:, 2])
    measured_kap = shape_curvature(X, u[:, 2], L)
    q_expected = flux * L * W
    qb, qt = float(rfheat[bottom].sum()), float(rfheat[top].sum())
    fs = max(E) * max(ALPHA) * max(p["top"], 1) * W * h
    ms = fs * h
    rr = rf[root]
    rc = X[root] - [0.0, 0.0, h / 2]
    result = {
        "nodes": len(X),
        "elements": len(conn),
        "heat_bottom_W": qb,
        "heat_top_W": qt,
        "expected_heat_W": q_expected,
        "heat_balance_error": abs(qb + qt) / max(abs(q_expected), 1.0),
        "heat_reference_error": abs(qt - q_expected) / max(abs(q_expected), 1.0),
        "temperature_error_K": float(np.max(abs(T - tr))),
        "force_balance_error": float(np.linalg.norm(rr.sum(0)) / fs),
        "moment_balance_error": float(np.linalg.norm(np.cross(rc, rr).sum(0)) / ms),
        "root_displacement_m": float(abs(u[root]).max()),
        "native_curvature_1_m": measured_kap,
        "analytical_curvature_1_m": kap,
        "curvature_error": abs(measured_kap - kap) / max(abs(kap), 1e-12),
    }
    write_json(out / "metrics.json", result)
    write_json(
        out / "config.json",
        {
            **p,
            "mesh": list(mesh),
            "reference_K": TREF,
            "E_Pa": E.tolist(),
            "alpha_1_K": ALPHA.tolist(),
            "k_W_mK": K.tolist(),
        },
    )
    feat = np.column_stack(
        [
            X / [L, W, h],
            np.broadcast_to([L, W, t1, t2, p["bottom"], p["top"]], (len(X), 6)),
        ]
    )
    y = np.column_stack([(T - TREF) / 20, u[:, 2] / (0.01 * L)])
    np.savez_compressed(
        out / "fields.npz",
        points_m=X,
        connectivity=conn,
        layer_lower=lower,
        temperature_K=T,
        temperature_analytical_K=tr,
        heat_reaction_W=rfheat,
        displacement_m=u,
        stress_Pa=s,
        strain=strain,
        reaction_N=rf,
        x=feat,
        y=y,
    )
    return feat, y, result


def generate(out):
    out.mkdir(parents=True, exist_ok=False)
    ds = designs()
    write_json(
        out / "plan.json", {"seed": SEED, "split": SPLIT, "cases": ds, "epochs": 80}
    )
    p = {"L": 0.05, "W": 0.004, "t1": 0.0005, "t2": 0.0005, "bottom": 10.0, "top": 20.0}
    levels = [
        native(p, out / f"mesh_{i}", m)[2]
        for i, m in enumerate(((12, 2, 1), (24, 3, 2), (48, 4, 4)))
    ]
    delta = abs(
        levels[-1]["native_curvature_1_m"] / levels[-2]["native_curvature_1_m"] - 1
    )
    write_json(
        out / "study.json",
        {
            "levels": levels,
            "curvature_change": delta,
            "criterion": 0.05,
            "reference_tolerance": 0.10,
        },
    )
    xx, yy = [], []
    for i, p in enumerate(ds):
        x, y, _ = native(p, out / f"case_{i:02d}", (24, 3, 2))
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
    d = np.load(out / "dataset.npz")
    x, y = d["x"], d["y"]
    train = SPLIT["train"]
    mean = x[train].reshape(-1, 9).mean(0)
    scale = x[train].reshape(-1, 9).std(0).clip(1e-9)
    tx = torch.tensor((x - mean) / scale, dtype=torch.float32)
    ty = torch.tensor(y, dtype=torch.float32)
    model = nn.Sequential(
        nn.Linear(9, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 2)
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
    base = np.broadcast_to(y[train].mean(0), y.shape)
    idx = SPLIT["locked"]
    report = SurrogateGateReport(
        model="pointwise MLP",
        bundle_id="civil_bonded_layers",
        field="T and vertical displacement",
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
    root = x[idx, :, 0] == 0
    gate("predicted_root", float(np.max(abs(pred[idx, :, 1][root]))), 0.02)
    T = pred[idx, :, 0] * 20
    bot = x[idx, :, 7]
    top = x[idx, :, 8]
    gate(
        "predicted_temperature_bounds_K",
        float(max(0.0, np.max(bot - T), np.max(T - top))),
        0.1,
    )
    study = json.loads((out / "study.json").read_text())
    gate("native_curvature_mesh", study["curvature_change"], study["criterion"])
    gate(
        "native_curvature_reference_fine",
        study["levels"][-1]["curvature_error"],
        study["reference_tolerance"],
    )
    for i in range(16):
        m = json.loads((out / f"case_{i:02d}" / "metrics.json").read_text())
        for name, tol in (
            ("heat_balance_error", 1e-5),
            ("heat_reference_error", 1e-5),
            ("temperature_error_K", 0.01),
            ("force_balance_error", 1e-4),
            ("moment_balance_error", 1e-4),
            ("root_displacement_m", 1e-12),
            ("curvature_error", 0.10),
        ):
            gate(f"native.{i}.{name}", m[name], tol)
    report.results.append(
        SurrogateGateResult(
            "full_surrogate_equilibrium",
            None,
            detail="Model predicts T and vertical displacement only, not heat/force reactions",
        )
    )
    report.results.append(
        SurrogateGateResult(
            "experimental_validation", None, detail="No measured specimens"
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

    i = SPLIT["locked"][0]
    d = np.load(out / f"case_{i:02d}" / "fields.npz")
    X = d["points_m"]
    pred = np.load(out / "predictions.npz")["prediction"][i]
    fig = plt.figure(figsize=(12, 4), constrained_layout=True)
    for j, (v, label) in enumerate(
        (
            (d["temperature_K"], "Native temperature K"),
            (d["displacement_m"][:, 2] * 1e6, "Native vertical displacement µm"),
            ((pred[:, 1] - d["y"][:, 1]), "Locked normalized displacement error"),
        )
    ):
        ax = fig.add_subplot(1, 3, j + 1, projection="3d")
        im = ax.scatter(*X.T, c=v, s=5, cmap="viridis")
        ax.set_box_aspect((5, 1, 0.4))
        ax.set_title(label, fontsize=8)
        fig.colorbar(im, ax=ax, shrink=0.6)
    fig.savefig(out / "bonded_layers.png", dpi=150)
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
