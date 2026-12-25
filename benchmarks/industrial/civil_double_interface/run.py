"""Low-load civilian double-interface sliding coupon: native CCX, immutable geometry split."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SEED = 16417
SPLIT = {"train": list(range(12)), "dev": list(range(12, 16)), "locked": list(range(16, 20))}
INPUTS = ["side_mm", "thickness_mm", "pressure_MPa", "friction", "slip_mm",
          "interface_index", "x_over_side", "z_over_side"]
OUTPUTS = ["pressure_over_nominal", "shear_magnitude_over_nominal"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def designs():
    rng = np.random.default_rng(SEED)
    return [{"lado": float(rng.uniform(8, 13)), "espessura": float(rng.uniform(2., 4.)), "pressao": float(rng.uniform(.08, .25)),
             "friccao": float(rng.uniform(.15, .45)), "deslizamento": float(rng.uniform(.008, .015)),
             "malha": 6, "E": 210000., "nu": .3} for _ in range(20)]


def native(params, directory):
    from dataclasses import replace

    from pinneapple_simulation.external_solvers.calculix.contact.cases import CASES
    from pinneapple_simulation.external_solvers.calculix.contact.run import run_case

    original = CASES["junta_dupla"]

    def instrument(p):
        built = original.build(p)
        # Observe independent signed reactions; no change to geometry, material or load.
        deck = built.deck.replace("*END STEP", "*NODE PRINT, NSET=CLAMP, TOTALS=YES\nRF\n"
                                  "*NODE PRINT, NSET=PULL, TOTALS=YES\nRF\n*END STEP")
        return replace(built, deck=deck, totals=("BFIX", "CLAMP", "PULL"))

    cases = {"junta_dupla": replace(original, build=instrument)}

    if not (.05 <= params["pressao"] <= .3 and 0 < params["deslizamento"] <= .02):
        raise ValueError("Only low-load classroom coupon settings in this study")
    r = run_case("junta_dupla", params, directory, timeout=180, cases=cases)
    result = {k: v for k, v in r.items() if k not in {"coords", "contact", "checks"}}
    result["checks"] = [c.as_dict() for c in r["checks"]]
    if r.get("ok"):
        reactions = r["measured"]["reactions"]
        f = r["analytic"]["friction"]
        lower, upper, pull = [reactions[k]["fx"] for k in ("BFIX", "CLAMP", "PULL")]
        independent = {"lower": abs(lower + f) / f, "upper": abs(upper + f) / f,
                       "pull": abs(pull - 2*f) / (2*f), "horizontal_balance": abs(lower + upper + pull) / (2*f)}
        for name, val in independent.items():
            result["checks"].append({"name": "measured." + name, "outcome": "pass" if val <= .02 else "fail",
                                     "value": val, "reference": 0., "detail": "Independent signed CCX force sum",
                                     "source": "Printed BFIX/CLAMP/PULL native reactions"})
        result["independent_errors"] = independent
    write_json(directory / "native.json", result)
    if not r.get("ok"):
        raise RuntimeError(f"native run failed: {directory}")
    nodes = sorted(r["interface"], key=lambda i: (r["coords"][i][1], r["coords"][i][0], r["coords"][i][2]))
    if len(nodes) != 2 * (params["malha"] + 1)**2 or not all(i in r["contact"] for i in nodes):
        raise ValueError("native contact field incomplete")
    a, p = params["lado"], params["pressao"]
    coords = np.array([r["coords"][i] for i in nodes])
    xy = coords[:, [0, 2]] / a
    surface = np.round(coords[:, 1] / params["espessura"]) - 1
    feat = np.column_stack([np.broadcast_to([params[k] for k in (
        "lado", "espessura", "pressao", "friccao", "deslizamento")], (len(nodes), 5)), surface, xy])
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
        p = {"lado": 10., "espessura": 3., "pressao": .1,
             "friccao": .3, "deslizamento": .01, "malha": n, "E": 210000., "nu": .3}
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
    from pinneapple_veriphysics.surrogate_gates import (
        SurrogateGateReport,
        SurrogateGateResult,
        relative_l2,
    )
    from torch import nn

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
    report = SurrogateGateReport(model="pointwise MLP", bundle_id="double_interface_civil_coupon", field="interface traction")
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
    mu = x[idx, :, 3]
    gate("coulomb_cone_absolute", float(np.max(np.maximum(shear - mu * p, 0.))), .02)
    # Nodal trapezoidal traction integral is an approximate diagnostic, NOT native reaction.
    w = np.outer([.5, 1, 1, 1, 1, 1, .5], [.5, 1, 1, 1, 1, 1, .5]).ravel() / 36
    native_integral = y[idx, :, 0].reshape(-1, 2, 49) @ w
    predicted_integral = p.reshape(-1, 2, 49) @ w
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
    render(out)


def render(out):
    import matplotlib.pyplot as plt

    y = np.load(out / "dataset.npz")["y"]
    pred = np.load(out / "predictions.npz")["prediction"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), constrained_layout=True)
    g = SPLIT["locked"][0]
    for j, row in enumerate(axes):
        sl = slice(49 * j, 49 * (j + 1))
        r, p = y[g, sl, 0], pred[g, sl, 0]
        side = ("lower", "upper")[j]
        for a, field, label in zip(row, (r, p, p-r),
                                   (f"CCX {side} p/P", f"Locked MLP {side} p/P", "Prediction error"), strict=True):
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

