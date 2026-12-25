"""Civil steady laminar water elbow; separate from the legacy turbulent lab case."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np

SEED = 22017
SPLIT = {"train": list(range(12)), "dev": list(range(12, 16)), "locked": list(range(16, 20))}
INPUTS = ["diameter_m", "Re", "radius_over_D", "arc_fraction"]
OUTPUTS = ["kinematic_pressure_over_straight_drop", "section_mean_axial_speed_over_U"]
NU = 1e-6


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def designs():
    rng = np.random.default_rng(SEED)
    return [{"D": float(rng.uniform(.03, .06)), "Re": float(rng.uniform(40, 150)),
             "R": float(rng.uniform(1.8, 2.6))} for _ in range(20)]


def phi_internal(text, n):
    if "format      binary" in text:
        raise ValueError("ASCII phi required")
    m = re.search(r"internalField\s+nonuniform\s+List<scalar>\s*(\d+)\s*\((.*?)\)\s*;", text, re.DOTALL)
    if m:
        vals = np.fromstring(m[2], sep=" ")
        if len(vals) != n or int(m[1]) != n:
            raise ValueError("native phi count mismatch")
        return vals
    m = re.search(r"internalField\s+uniform\s+([^;]+);", text)
    if not m:
        raise ValueError("native phi internal missing")
    return np.full(n, float(m[1]))


def native(p, out, density=1, straight=False):
    from pinneapple_data.cae.foam import read_boundary_values
    from pinneapple_simulation.numerical_solvers.external_flow import CaseFields
    from pinneapple_simulation.numerical_solvers.internal_flow import (
        InternalFlow,
        Route,
        _project,
    )

    if not (.025 <= p["D"] <= .065 and 30 <= p["Re"] <= 170 and 1.7 <= p["R"] <= 2.7):
        raise ValueError("Outside this ordinary low-Re water study")
    if out.exists():
        raise FileExistsError(out)
    route = Route(D=p["D"]).straight(20) if straight else Route(D=p["D"]).straight(8).bend(p["R"], 90).straight(12)
    # Density indexes three mesh tiers, not physical density.
    n, nr, ds = ((3, 2, .8), (4, 3, .6), (6, 5, .4))[density]
    flow = InternalFlow(route, Re=p["Re"], nu=NU, turbulent=False, n_core=n, n_radial=nr,
                        wall_grading=1., axial_cell_D=ds, iterations=500)
    out = out.resolve()
    flow.write(str(out), procs=1)
    write_json(out / "config.json", {**p, "straight": straight, "mesh_tier": density,
                 "nu_m2_s": NU, "segments": route.segments, "n_core": n, "n_radial": nr, "axial_cell_D": ds})
    for cmd in ("blockMesh", "checkMesh", "simpleFoam"):
        if cmd == "simpleFoam":
            flow._inlet_values(str(out))
        with (out / f"log.{cmd}").open("w") as log:
            subprocess.run([cmd, "-case", str(out)], stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
    cf = CaseFields(str(out))
    mesh = cf.mesh.poly
    phi_bytes = (out / cf.time / "phi").read_bytes()
    bphi = read_boundary_values(phi_bytes, cf.mesh, 1, strict=True).ravel()
    iphi = phi_internal(phi_bytes.decode("ascii"), mesh.n_internal)
    all_phi = np.r_[iphi, bphi]
    if not np.isfinite(all_phi).all() or len(all_phi) != mesh.n_faces:
        raise ValueError("native phi boundary missing")
    sums = np.zeros(cf.n_cells)
    np.add.at(sums, mesh.owner, all_phi)
    np.add.at(sums, mesh.neighbour[:mesh.n_internal], -iphi)
    qb = {}
    wall_speed = None
    u_bc = read_boundary_values((out / cf.time / "U").read_bytes(), cf.mesh, 3, strict=True)
    for patch in cf.patches():
        off = patch["startFace"] - mesh.n_internal
        end = off + patch["nFaces"]
        qb[patch["name"]] = float(bphi[off:end].sum())
        if patch["name"] == "wall":
            wall_speed = float(np.linalg.norm(u_bc[off:end], axis=1).max())
    q = abs(qb["inlet"])
    if q <= 0 or wall_speed is None:
        raise ValueError("invalid native flux")
    st = route.stations()
    centers = cf.cg["centres"]
    volumes = np.abs(cf.cg["volumes"])
    s, radius, ax = _project(centers, st, cf.U)
    L = route.length
    # Volume-weighted sections; not exact fluxes. Actual solver face phi checked separately.
    bins = 24
    sid = np.minimum((s / L * bins).astype(int), bins-1)
    weights = np.bincount(sid, weights=volumes, minlength=bins)
    keep = weights > 0
    sm = np.bincount(sid, weights=volumes * s / L, minlength=bins)[keep] / weights[keep]
    pm = np.bincount(sid, weights=volumes * cf.p, minlength=bins)[keep] / weights[keep]
    um = np.bincount(sid, weights=volumes * ax, minlength=bins)[keep] / weights[keep]
    xq = np.linspace(.04, .96, 48)
    scale = 32 * NU * flow.U * L / p["D"]**2
    feat = np.column_stack([np.broadcast_to([p["D"], p["Re"], p["R"]], (len(xq), 3)), xq])
    labels = np.column_stack([np.interp(xq, sm, pm) / scale, np.interp(xq, sm, um) / flow.U])
    mid = (sm > .25) & (sm < .75)
    gradient = float(-np.polyfit(sm[mid] * L, pm[mid], 1)[0])
    metric = {"cells": cf.n_cells, "iterations": int(float(cf.time)),
              "solver_converged": "SIMPLE solution converged" in (out / "log.simpleFoam").read_text(),
              "mesh_ok": "Mesh OK." in (out / "log.checkMesh").read_text(),
              "patch_flux_m3_s": qb, "global_flux_error": abs(sum(qb.values())) / q,
              "cell_flux_max_over_inlet": float(np.max(abs(sums)) / q),
              "wall_speed_m_s": wall_speed,
              "section_pressure_drop_normalized": float(labels[0, 0]-labels[-1, 0]),
              "section_mean_error": float(np.max(abs(labels[:, 1]-1))),
              "straight_gradient_relative_error": abs(gradient / (32 * NU * flow.U / p["D"]**2)-1) if straight else None}
    write_json(out / "metrics.json", metric)
    np.savez_compressed(out / "fields.npz", centers_m=centers, volumes=volumes, p_kinematic=cf.p,
                        U_m_s=cf.U, phi_m3_s=all_phi, projected_s_m=s, radius_m=radius, axial_m_s=ax,
                        x=feat, y=labels)
    return feat, labels, metric


def generate(out):
    out.mkdir(parents=True, exist_ok=False)
    cases = designs()
    write_json(out / "plan.json", {"cases": cases, "split": SPLIT, "seed": SEED, "epochs": 80})
    nominal = {"D": .04, "Re": 100., "R": 2.}
    levels = [native(nominal, out / f"mesh_{i}", i)[2] for i in range(3)]
    straight = native(nominal, out / "straight_reference", 2, straight=True)[2]
    drop = [r["section_pressure_drop_normalized"] for r in levels]
    delta = abs(drop[-1] - drop[-2]) / abs(drop[-1])
    write_json(out / "study.json", {"mesh": levels, "straight": straight, "relative_change": delta,
                                   "mesh_threshold": .08, "straight_threshold": .08})
    xx, yy = [], []
    for i, p in enumerate(cases):
        x, y, _ = native(p, out / f"case_{i:02d}")
        xx.append(x)
        yy.append(y)
        print(f"native {i+1}/20", flush=True)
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
    mean, scale = x[train].reshape(-1, 4).mean(0), x[train].reshape(-1, 4).std(0).clip(1e-9)
    tx = torch.tensor((x - mean) / scale, dtype=torch.float32)
    ty = torch.tensor(y, dtype=torch.float32)
    model = nn.Sequential(nn.Linear(4, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 2))
    opt = torch.optim.Adam(model.parameters(), lr=.003)
    losses = []
    for _ in range(80):
        opt.zero_grad()
        loss = (model(tx[train]) - ty[train]).square().mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    torch.save({"state_dict": model.state_dict(), "mean": mean.tolist(), "scale": scale.tolist(),
                "inputs": INPUTS, "outputs": OUTPUTS, "epochs": 80, "seed": SEED}, out / "model.pt")
    with torch.no_grad():
        pred = model(tx).numpy()
    base = np.broadcast_to(y[train].mean(0), y.shape)
    idx = SPLIT["locked"]
    report = SurrogateGateReport(model="pointwise MLP", bundle_id="civil_laminar_elbow", field="section profiles")

    def gate(name, value, tol):
        report.results.append(SurrogateGateResult(name, bool(value <= tol), float(value), float(tol)))

    metrics = {k: {name: {"model": relative_l2(pred[ids, :, j], y[ids, :, j]),
                          "baseline": relative_l2(base[ids, :, j], y[ids, :, j])}
                   for j, name in enumerate(OUTPUTS)} for k, ids in SPLIT.items()}
    for name, m in metrics["locked"].items():
        gate(name + ".accuracy", m["model"], .10)
        gate(name + ".baseline", m["model"], m["baseline"])
    gate("predicted_section_mean_error", float(np.max(abs(pred[idx, :, 1] - 1))), .08)
    gate("predicted_positive_drop", float(max(0., -np.min(pred[idx, 0, 0] - pred[idx, -1, 0]))), 0.)
    study = json.loads((out / "study.json").read_text())
    gate("mesh_pressure_sensitivity", study["relative_change"], study["mesh_threshold"])
    gate("straight_hagen_poiseuille", study["straight"]["straight_gradient_relative_error"], study["straight_threshold"])
    for i in range(20):
        m = json.loads((out / f"case_{i:02d}" / "metrics.json").read_text())
        for name in ("solver_converged", "mesh_ok"):
            gate(f"native.{i}.{name}", 0. if m[name] else 1., 0.)
        for name, tol in (("global_flux_error", 1e-5), ("cell_flux_max_over_inlet", 1e-5),
                          ("wall_speed_m_s", 1e-12), ("section_mean_error", .08)):
            gate(f"native.{i}.{name}", m[name], tol)
    report.results.append(SurrogateGateResult("full_surrogate_conservation", None,
                          detail="Section-average surrogate has no face flux or wall velocity field"))
    report.results.append(SurrogateGateResult("experimental_validation", None, detail="No measured data"))
    write_json(out / "report.json", {"status": "REJECT" if report.failed else "REVIEW", "metrics": metrics,
               "gates": [r.to_dict() for r in report.results], "epochs": 80, "split": SPLIT, "loss": losses,
               "parameters": sum(p.numel() for p in model.parameters()),
               "dataset_sha256": sha(out / "dataset.npz"), "model_sha256": sha(out / "model.pt")})
    np.savez_compressed(out / "predictions.npz", prediction=pred, baseline=base)
    render(out)


def render(out):
    import matplotlib.pyplot as plt

    d = np.load(out / "dataset.npz")
    pred = np.load(out / "predictions.npz")["prediction"]
    case = SPLIT["locked"][0]
    field = np.load(out / f"case_{case:02d}" / "fields.npz")
    c, u = field["centers_m"], np.linalg.norm(field["U_m_s"], axis=1)
    fig = plt.figure(figsize=(12, 5), constrained_layout=True)
    ax = fig.add_subplot(121, projection="3d")
    im = ax.scatter(*c.T, c=u, s=3, cmap="viridis")
    fig.colorbar(im, ax=ax, label="Native speed (m/s)", shrink=.7)
    ax.set_title("Native water elbow")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax = fig.add_subplot(122)
    for j, name in enumerate(("pressure", "mean speed")):
        ax.plot(d["x"][case, :, -1], d["y"][case, :, j], label=f"Native {name}")
        ax.plot(d["x"][case, :, -1], pred[case, :, j], "--", label=f"MLP {name}")
    ax.set(xlabel="Arc fraction", ylabel="Normalized section quantity", title="Locked profile")
    ax.legend()
    fig.savefig(out / "elbow.png", dpi=150)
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
