"""Low-load elastic square-bar teaching specimen; no design or load rating."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SEED = 22717
E = 2.1e9
NU = 0.3


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def designs():
    rng = np.random.default_rng(SEED)
    return [
        {
            "L": float(rng.uniform(0.18, 0.22)),
            "a": float(rng.uniform(0.018, 0.022)),
            "T": float(rng.uniform(0.0005, 0.0015)),
        }
        for _ in range(16)
    ]


def analytical(p):
    # Classical square cross-section Saint-Venant reference, no capacity or strength estimate.
    G = E / (2 * (1 + NU))
    return p["T"] / (0.1406 * G * p["a"] ** 4), p["T"] / (0.208 * p["a"] ** 3)


def native(p, out, mesh):
    from pinneapple_simulation.external_solvers.calculix.frd import read_frd
    from pinneapple_simulation.external_solvers.calculix.runner import run_ccx
    from pinneapple_simulation.external_solvers.calculix.study import (
        FEModel,
        Material,
        Static,
    )
    from pinneapple_simulation.numerical_solvers.solid_fem import SolidFEM, box_mesh

    L, a, T = (p[k] for k in ("L", "a", "T"))
    if not (0.16 <= L <= 0.24 and 0.016 <= a <= 0.024 and 0.0004 <= T <= 0.002):
        raise ValueError("Only bounded low-load civil educational square-bar specimen")
    out.mkdir(parents=True, exist_ok=False)
    g = box_mesh(L, a, a, *mesh)
    X = g.nodes
    root = g.nodes_on(x=0.0)
    end = g.face_nodes("x+")
    fem = SolidFEM(g, E, NU)
    fem.fix(root)
    r = X[end][:, 1:]
    # Preserve the original lab's specified distributed nodal couple.
    tang = np.column_stack([-r[:, 1], r[:, 0]])
    tang *= T / np.sum(r * r)
    fem._f.reshape(-1, 3)[end, 1:] += tang
    result = fem.solve()
    applied = fem._f.reshape(-1, 3)
    m = FEModel.from_hexmesh(g, "C3D8I")
    m.material = Material("illustrative", E, NU, 1000.0)
    loads = [([i], tuple(f)) for i, f in enumerate(applied) if np.any(f)]
    step = Static(fix=[(root, (1, 2, 3))], loads=loads)
    (out / "job.inp").write_text(m.deck(step))
    write_json(out / "config.json", {**p, "mesh": list(mesh), "E_Pa": E, "nu": NU})
    run = run_ccx(str(out), "job", threads=1, timeout=120, backend="native")
    (out / "ccx.log").write_text(run.stdout)
    if (
        run.returncode != 0
        or "JOB FINISHED" not in run.stdout.upper()
        or "*ERROR" in run.stdout.upper()
    ):
        raise RuntimeError("native CCX failed")
    fr = read_frd(run.frd)
    order = np.argsort(fr.node_ids)
    if not np.array_equal(fr.node_ids[order], np.arange(1, len(X) + 1)):
        raise ValueError("native node IDs mismatch")
    u, s, rf = [
        fr.field(k)[order, :w] for k, w in (("DISP", 3), ("STRESS", 6), ("FORC", 3))
    ]
    if not all(np.isfinite(v).all() for v in (u, s, rf)):
        raise ValueError("nonfinite native response")
    # Global force and moment resultant independently from applied nodal forces.
    force_scale = T / a
    load_torque = np.cross(X, applied).sum(0)
    root_torque = np.cross(X[root], rf[root]).sum(0)
    force_error = float(np.linalg.norm(rf[root].sum(0) + applied.sum(0)) / force_scale)
    moment_error = float(np.linalg.norm(load_torque + root_torque) / T)
    load_torque_error = float(np.linalg.norm(load_torque - [T, 0, 0]) / T)
    xx = np.unique(X[:, 0])
    angle = []
    for x in xx:
        ids = g.nodes_on(x=x)
        yz = X[ids, 1:]
        du = u[ids, 1:]
        den = np.sum(yz * yz)
        angle.append(float(np.sum(yz[:, 0] * du[:, 1] - yz[:, 1] * du[:, 0]) / den))
    angle = np.array(angle)
    inside = (xx > 0.3 * L) & (xx < 0.7 * L)
    rate = float(np.polyfit(xx[inside], angle[inside], 1)[0])
    mid = g.nodes_on(x=L / 2, y=a / 2, z=0.0)
    if len(mid) != 1:
        raise ValueError("middle outer face node absent")
    shear = float(abs(s[mid, 5]).mean())
    rate_ref, shear_ref = analytical(p)
    cross_solver = float(np.max(abs(result.u - u)) / np.max(abs(u)))
    K_e, *_ = fem._element_matrices()
    dof = (3 * g.elements[:, :, None] + np.arange(3)).reshape(len(g.elements), 24)
    ue = result.u.ravel()[dof]
    energy = 0.5 * float(np.einsum("mi,mij,mj->", ue, K_e, ue))
    work = 0.5 * float(np.sum(result.u * applied))
    energy_error = abs(energy - work) / max(abs(work), 1e-30)
    metrics = {
        "nodes": len(X),
        "elements": len(g.elements),
        "twist_rate_rad_m": rate,
        "twist_reference_rad_m": rate_ref,
        "twist_error": abs(rate / rate_ref - 1),
        "shear_Pa": shear,
        "shear_reference_Pa": shear_ref,
        "shear_error": abs(shear / shear_ref - 1),
        "force_error": force_error,
        "moment_error": moment_error,
        "applied_torque_error": load_torque_error,
        "same_mesh_displacement_error": cross_solver,
        "strain_energy_J": energy,
        "half_work_J": work,
        "energy_error": energy_error,
    }
    write_json(out / "metrics.json", metrics)
    np.savez_compressed(
        out / "fields.npz",
        points_m=X,
        connectivity=g.elements,
        applied_N=applied,
        native_u_m=u,
        native_stress_Pa=s,
        native_reaction_N=rf,
        builtin_u_m=result.u,
        builtin_stress_Pa=result.stress,
        builtin_reaction_N=result.reactions,
        axial_position_m=xx,
        twist_angle_rad=angle,
    )
    return metrics


def campaign(out):
    from pinneapple_veriphysics.surrogate_gates import (
        SurrogateGateReport,
        SurrogateGateResult,
    )

    out.mkdir(parents=True, exist_ok=False)
    ds = designs()
    write_json(
        out / "plan.json",
        {
            "seed": SEED,
            "cases": ds,
            "training": "none; analytical and independent native verification",
        },
    )
    p = {"L": 0.2, "a": 0.02, "T": 0.001}
    levels = [
        native(p, out / f"mesh_{i}", m)
        for i, m in enumerate(((16, 4, 4), (24, 6, 6), (36, 8, 8)))
    ]
    delta_twist = abs(
        levels[-1]["twist_rate_rad_m"] / levels[-2]["twist_rate_rad_m"] - 1
    )
    delta_shear = abs(levels[-1]["shear_Pa"] / levels[-2]["shear_Pa"] - 1)
    write_json(
        out / "study.json",
        {
            "levels": levels,
            "twist_mesh_change": delta_twist,
            "shear_mesh_change": delta_shear,
        },
    )
    report = SurrogateGateReport(
        model="no learned model",
        bundle_id="civil_elastic_square_bar",
        field="static torsion",
    )

    def gate(name, value, tol):
        report.results.append(
            SurrogateGateResult(name, bool(value <= tol), float(value), float(tol))
        )

    gate("mesh.twist", delta_twist, 0.05)
    gate("mesh.shear", delta_shear, 0.05)
    rows = []
    for i, p in enumerate(ds):
        r = native(p, out / f"case_{i:02d}", (24, 6, 6))
        rows.append({**p, **r})
        for name, tol in (
            ("twist_error", 0.03),
            ("shear_error", 0.06),
            ("force_error", 1e-4),
            ("moment_error", 1e-4),
            ("applied_torque_error", 1e-10),
            ("same_mesh_displacement_error", 0.001),
            ("energy_error", 1e-7),
        ):
            gate(f"native.{i}.{name}", r[name], tol)
        print(f"native {i + 1}/16", flush=True)
    write_json(out / "dataset.json", rows)
    report.results.append(
        SurrogateGateResult(
            "learned_surrogate",
            None,
            detail="Independent native/analytical reference sufficient",
        )
    )
    report.results.append(
        SurrogateGateResult(
            "experimental_validation", None, detail="No measured specimen data"
        )
    )
    write_json(
        out / "report.json",
        {
            "status": "REJECT" if report.failed else "REVIEW",
            "gates": [r.to_dict() for r in report.results],
            "dataset_sha256": sha(out / "dataset.json"),
            "model": None,
            "training": None,
        },
    )
    render(out)


def render(out):
    import matplotlib.pyplot as plt

    d = np.load(out / "mesh_2" / "fields.npz")
    X = d["points_m"]
    fig = plt.figure(figsize=(10, 4), constrained_layout=True)
    ax = fig.add_subplot(121, projection="3d")
    im = ax.scatter(*X.T, c=d["native_stress_Pa"][:, 5], s=4, cmap="coolwarm")
    ax.set_box_aspect((5, 1, 1))
    ax.set_title("Native shear field (Pa)")
    fig.colorbar(im, ax=ax, shrink=0.7)
    ax = fig.add_subplot(122)
    x = d["axial_position_m"]
    th = d["twist_angle_rad"]
    ax.plot(x, th * 1e6, ".", label="Native section angle")
    ax.plot(
        x,
        analytical({"L": 0.2, "a": 0.02, "T": 0.001})[0] * x * 1e6,
        "--",
        label="Analytical rate",
    )
    ax.set(
        xlabel="x (m)",
        ylabel="Twist angle (µrad)",
        title="Independent static reference",
    )
    ax.legend()
    fig.savefig(out / "square_bar.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    campaign(parser.parse_args().out)
