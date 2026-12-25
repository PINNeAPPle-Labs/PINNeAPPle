"""Low-load civilian static inclined coupon: native CCX, immutable geometry split."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SEED = 16617
SPLIT = {"train": list(range(12)), "dev": list(range(12, 16)), "locked": list(range(16, 20))}
INPUTS = ["side_mm", "base_height_mm", "block_height_mm", "vertical_load_N",
          "friction", "angle_deg", "x_over_side", "z_over_side"]
OUTPUTS = ["pressure_over_nominal", "shear_magnitude_over_nominal"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def designs():
    rng = np.random.default_rng(SEED)
    return [{"lado": float(rng.uniform(8, 13)), "altura_base": float(rng.uniform(3, 5)),
             "altura_bloco": float(rng.uniform(3, 5)), "carga": float(rng.uniform(2., 8.)),
             "friccao": float(rng.uniform(.45, .65)), "angulo": float(rng.uniform(5., 12.)),
             "malha": 6, "E": 210000., "nu": .3} for _ in range(20)]


def native(params, directory):
    from pinneapple_simulation.external_solvers.calculix.contact.run import run_case

    if not (1. <= params["carga"] <= 10. and 4. <= params["angulo"] <= 12.
            and .45 <= params["friccao"] <= .7 and 7. <= params["lado"] <= 14.):
        raise ValueError("Only low-load classroom coupon settings in this study")
    r = run_case("rampa", params, directory, timeout=180)
    result = {k: v for k, v in r.items() if k not in {"coords", "contact", "checks"}}
    result["checks"] = [c.as_dict() for c in r["checks"]]
    if r.get("ok"):
        rx = r["measured"]["reactions"]["BFIX"]
        force = params["carga"]
        theta = np.deg2rad(params["angulo"])
        normal = -np.sin(theta) * rx["fx"] + np.cos(theta) * rx["fy"]
        tangent = np.cos(theta) * rx["fx"] + np.sin(theta) * rx["fy"]
        errors = {"global_x": abs(rx["fx"]) / force, "global_y": abs(rx["fy"] - force) / force,
                  "normal": abs(normal - force * np.cos(theta)) / force,
                  "tangent": abs(tangent - force * np.sin(theta)) / force}
        for name, val in errors.items():
            result["checks"].append({"name": "independent." + name, "outcome": "pass" if val <= .02 else "fail",
                                     "value": val, "reference": 0., "detail": "Signed support reaction equilibrium",
                                     "source": "Native BFIX total and prescribed vertical load"})
        result["independent_errors"] = errors
    write_json(directory / "native.json", result)
    if not r.get("ok"):
        raise RuntimeError(f"native run failed: {directory}")
    nodes = sorted(r["interface"], key=lambda i: (r["coords"][i][0], r["coords"][i][2]))
    if len(nodes) != (params["malha"] + 1)**2 or not all(i in r["contact"] for i in nodes):
        raise ValueError("native contact field incomplete")
    a = params["lado"]
    theta = np.deg2rad(params["angulo"])
    # Inclined nominal surface area a^2/cos(theta); vertical load resolves to F*cos(theta).
    p = params["carga"] * np.cos(theta)**2 / a**2
    xy = np.array([r["coords"][i] for i in nodes])[:, [0, 2]] / a
    feat = np.column_stack([np.broadcast_to([params[k] for k in (
        "lado", "altura_base", "altura_bloco", "carga", "friccao", "angulo")], (len(nodes), 6)), xy])
    labels = np.array([[r["contact"][i]["pressure"],
                        np.hypot(r["contact"][i]["shear1"], r["contact"][i]["shear2"])]
                       for i in nodes]) / p
    if not np.isfinite(labels).all():
        raise ValueError("nonfinite native labels")
    np.savez_compressed(directory / "interface.npz", x=feat, y=labels, node_ids=nodes,
                        coords_mm=np.array([r["coords"][i] for i in nodes]))
    return feat, labels, result


def generate(out):
    out.mkdir(parents=True, exist_ok=False)
    study = []
    for n in (3, 4, 6, 8):
        p = {"lado": 10., "altura_base": 4., "altura_bloco": 4., "carga": 5.,
             "friccao": .5, "angulo": 10., "malha": n, "E": 210000., "nu": .3}
        _, _, r = native(p, out / f"mesh_{n}")
        study.append({"mesh": n, "metrics": r["measured"], "checks": r["checks"]})
    # Convergence criteria fixed before the independent campaign.
    p3, p4 = study[-2]["metrics"], study[-1]["metrics"]
    delta = abs(p4["peak_pressure"] - p3["peak_pressure"]) / p4["peak_pressure"]
    write_json(out / "study.json", {"levels": study, "peak_pressure_relative_change": delta,
                                  "criterion": .05, "passed": bool(delta <= .05)})
    cases = designs()
    write_json(out / "plan.json", {"seed": SEED, "split": SPLIT, "cases": cases,
                                  "inputs": INPUTS, "outputs": OUTPUTS, "epochs": 80})
    xx, yy = [], []
    for i, p in enumerate(cases):
        x, y, _ = native(p, out / f"case_{i:02d}")
        xx.append(x)
        yy.append(y)
        print(f"native case {i+1}/20", flush=True)
    np.savez_compressed(out / "dataset.npz", x=np.array(xx), y=np.array(yy))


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
    mean = x[train].reshape(-1, 8).mean(axis=0)
    scale = x[train].reshape(-1, 8).std(axis=0).clip(1e-8)
    tx = torch.tensor((x - mean) / scale, dtype=torch.float32)
    ty = torch.tensor(y, dtype=torch.float32)
    model = nn.Sequential(nn.Linear(8, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 2))
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    losses = []
    for _ in range(80):
        optimizer.zero_grad()
        loss = (model(tx[train]) - ty[train]).square().mean()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    torch.save({"state_dict": model.state_dict(), "mean": mean.tolist(), "scale": scale.tolist(),
                "inputs": INPUTS, "outputs": OUTPUTS, "seed": SEED, "epochs": 80}, out / "model.pt")
    with torch.no_grad():
        pred = model(tx).numpy()
    baseline = np.broadcast_to(y[train].mean(axis=0), y.shape)
    idx = SPLIT["locked"]
    report = SurrogateGateReport(model="pointwise MLP", bundle_id="inclined_civil_static_coupon", field="interface traction")
    def gate(name, value, tol):
        report.results.append(SurrogateGateResult(name, bool(value <= tol), float(value), float(tol)))
    metrics = {}
    for key, ids in SPLIT.items():
        metrics[key] = {name: {"model": relative_l2(pred[ids, :, j], y[ids, :, j]),
                               "baseline": relative_l2(baseline[ids, :, j], y[ids, :, j])}
                        for j, name in enumerate(OUTPUTS)}
    for name, m in metrics["locked"].items():
        gate(name + ".accuracy", m["model"], .10)
        gate(name + ".baseline", m["model"], m["baseline"])
    p, shear = pred[idx, :, 0], pred[idx, :, 1]
    gate("nonnegative_traction", float(max(0., -p.min(), -shear.min())), 1e-6)
    mu = x[idx, :, 4]
    gate("coulomb_cone_absolute", float(np.max(np.maximum(shear - mu * p, 0.))), .02)
    # Nodal trapezoidal traction integral is an approximate diagnostic, NOT native reaction.
    w = np.outer([.5, 1, 1, 1, 1, 1, .5], [.5, 1, 1, 1, 1, 1, .5]).ravel() / 36
    native_integral = y[idx, :, 0] @ w
    predicted_integral = p @ w
    gate("native_nodal_integral", float(np.max(abs(native_integral - 1))), .10)
    gate("prediction_nodal_integral", float(np.max(abs(predicted_integral - 1))), .10)
    study = json.loads((out / "study.json").read_text())
    gate("native_mesh_peak_pressure", study["peak_pressure_relative_change"], study["criterion"])
    for i in range(20):
        native_report = json.loads((out / f"case_{i:02d}" / "native.json").read_text())
        for c in native_report["checks"]:
            passed = {"pass": True, "fail": False, "inconclusive": None}[c["outcome"]]
            report.results.append(SurrogateGateResult(f"native.{i}.{c['name']}", passed,
                                 detail=c["detail"], tool="CalculiX native contact verification"))
    report.results.append(SurrogateGateResult("experimental_validation", None,
                          detail="No measured coupon data; no qualification"))
    report.results.append(SurrogateGateResult("full_surrogate_equilibrium", None,
                          detail="Surface-only surrogate does not predict body stress or support reactions"))
    status = "REJECT" if report.failed else "REVIEW"
    write_json(out / "report.json", {"status": status, "metrics": metrics,
               "split": SPLIT, "epochs": 80, "loss": losses,
               "parameters": sum(p.numel() for p in model.parameters()),
               "gates": [r.to_dict() for r in report.results],
               "dataset_sha256": sha(out / "dataset.npz"), "model_sha256": sha(out / "model.pt")})
    np.savez_compressed(out / "predictions.npz", prediction=pred, baseline=baseline)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.5), constrained_layout=True)
    g = idx[0]
    for a, field, label in zip(ax, (y[g, :, 0], pred[g, :, 0], pred[g, :, 0]-y[g, :, 0]),
                               ("CCX native p/P", "Locked MLP p/P", "Prediction error"), strict=True):
        im = a.imshow(field.reshape(7, 7).T, origin="lower", extent=[0, 1, 0, 1])
        a.set_title(label)
        a.set_xlabel("x / side")
        a.set_ylabel("z / side")
        fig.colorbar(im, ax=a)
    fig.savefig(out / "contact.png", dpi=150)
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
