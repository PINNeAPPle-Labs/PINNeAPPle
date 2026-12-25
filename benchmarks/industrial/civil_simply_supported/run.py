"""Separate low-load civil teaching beam with original line-support conditions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pinneapple_lab.experiments.structures import build
from pinneapple_simulation.external_solvers.calculix.frd import read_frd
from pinneapple_simulation.external_solvers.calculix.runner import run_ccx
from pinneapple_simulation.external_solvers.calculix.study import (
    FEModel,
    Material,
    Static,
)

TIERS = ((20, 2, 2), (40, 4, 4), (60, 8, 8))
PRESSURE = 100.0


def native(out, tier):
    """Actual original geometry/supports; replace load before solver execution."""
    out.mkdir(parents=True, exist_ok=False)
    mesh, fem, _, model = build("simply_supported", elements=TIERS[tier])
    L, W, H, E, nu = (model[k] for k in ("L", "W", "H", "E", "nu"))
    X = mesh.nodes
    # Replace legacy load with low prescribed classroom uniform top traction
    # before either solver; no original larger load is executed.
    fem._f[:] = 0
    fem.pressure(mesh.face_nodes("z+"), PRESSURE)
    applied = fem._f.reshape(-1, 3).copy()
    P = PRESSURE * L * W
    if np.linalg.norm(applied.sum(0) - [0, 0, -P]) > 1e-10:
        raise ValueError("consistent load resultant mismatch")
    built = fem.solve()
    fixed_mask = np.zeros_like(X, dtype=bool)
    for dof, val in fem._fixed.items():
        if val != 0:
            raise ValueError("unexpected nonzero prescribed support")
        fixed_mask[dof // 3, dof % 3] = True
    fixed = [(np.flatnonzero(fixed_mask[:, j]), j + 1) for j in range(3)]
    loads = [([i], tuple(v)) for i, v in enumerate(applied) if np.any(v)]
    ccx = FEModel.from_hexmesh(mesh, "C3D8I")
    ccx.material = Material("steel", E, nu, 7850.0)
    (out / "job.inp").write_text(ccx.deck(Static(fix=fixed, loads=loads)))
    (out / "settings.json").write_text(
        json.dumps(
            {
                "geometry_m": [L, W, H],
                "mesh": TIERS[tier],
                "pressure_Pa": PRESSURE,
                "material_E": E,
                "nu": nu,
                "original_supports": True,
                "original_load_executed": False,
            },
            indent=2,
        )
    )
    r = run_ccx(str(out), "job", threads=1, timeout=180, backend="native")
    (out / "ccx.log").write_text(r.stdout)
    if (
        r.returncode != 0
        or "JOB FINISHED" not in r.stdout.upper()
        or "*ERROR" in r.stdout.upper()
    ):
        raise RuntimeError("native CCX failed")
    fr = read_frd(r.frd)
    order = np.argsort(fr.node_ids)
    if not np.array_equal(fr.node_ids[order], np.arange(1, len(X) + 1)):
        raise ValueError("native IDs missing")
    u, s, rf = [
        fr.field(k)[order, :w] for k, w in (("DISP", 3), ("STRESS", 6), ("FORC", 3))
    ]
    if not all(np.isfinite(v).all() for v in (u, s, rf)):
        raise ValueError("nonfinite native")
    reaction = np.where(fixed_mask, rf, 0)
    force = float(np.linalg.norm(reaction.sum(0) + applied.sum(0)) / P)
    moment = float(np.linalg.norm(np.cross(X, reaction + applied).sum(0)) / (P * L))
    left = mesh.nodes_on(x=0, z=-H / 2)
    right = mesh.nodes_on(x=L, z=-H / 2)
    support = [float(reaction[left, 2].sum()), float(reaction[right, 2].sum())]
    mid = mesh.nodes_on(x=L / 2, z=0)
    fiber = mesh.nodes_on(x=L / 2, z=-H / 2)
    q = PRESSURE * W
    inertia = W * H**3 / 12
    G = E / (2 * (1 + nu))
    ref_d = 5 * q * L**4 / (384 * E * inertia) + q * L**2 / (8 * (5 / 6) * G * W * H)
    eb = 5 * q * L**4 / (384 * E * inertia)
    ref_s = q * L**2 / 8 * (H / 2) / inertia
    d = float(-u[mid, 2].mean())
    stress = float(abs(s[fiber, 0].mean()))
    # Independent assembled condensed built-in stiffness and external work.
    ke, *_ = fem._element_matrices()
    ids = (3 * mesh.elements[:, :, None] + np.arange(3)).reshape(len(mesh.elements), 24)
    ue = built.u.ravel()[ids]
    energy = 0.5 * float(np.einsum("mi,mij,mj->", ue, ke, ue))
    work = 0.5 * float(np.sum(applied * built.u))
    result = {
        "tier": tier,
        "nodes": len(X),
        "elements": len(mesh.elements),
        "force_error": force,
        "moment_error": moment,
        "left_right_reaction_N": support,
        "reaction_partition_error": float(
            np.max(abs(np.asarray(support) / (P / 2) - 1))
        ),
        "fixed_error": float(abs(u[fixed_mask]).max()),
        "mid_deflection_m": d,
        "deflection_reference_m": ref_d,
        "euler_bernoulli_deflection_m": eb,
        "deflection_error": abs(d / ref_d - 1),
        "mid_fibre_error": abs(stress / ref_s - 1),
        "ccx_builtin_max_relative": float(abs(u - built.u).max() / abs(u).max()),
        "builtin_energy_J": energy,
        "builtin_half_work_J": work,
        "builtin_energy_error": abs(energy - work) / abs(work),
    }
    np.savez_compressed(
        out / "fields.npz",
        coords=X,
        elements=mesh.elements,
        boundary_faces=mesh.boundary_faces(),
        native_displacement=u,
        native_stress=s,
        native_reactions=rf,
        builtin_displacement=built.u,
        builtin_stress=built.stress,
        builtin_reactions=built.reactions,
        applied=applied,
        fixed_mask=fixed_mask,
    )
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    return result


def summarize(out):
    import hashlib

    import matplotlib

    from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult

    rows = [
        json.loads((out / f"tier{i}" / "metrics.json").read_text()) for i in range(3)
    ]
    gates = []
    for i, row in enumerate(rows):
        with np.load(out / f"tier{i}" / "fields.npz") as d:
            P = float(abs(d["applied"][:, 2].sum()))
            row["builtin_force_error"] = float(
                np.linalg.norm((d["builtin_reactions"] + d["applied"]).sum(0)) / P
            )
            row["builtin_moment_error"] = float(
                np.linalg.norm(
                    np.cross(d["coords"], d["builtin_reactions"] + d["applied"]).sum(0)
                )
                / (P * np.ptp(d["coords"][:, 0]))
            )
        for k, tol in (
            ("force_error", 1e-5),
            ("moment_error", 1e-5),
            ("reaction_partition_error", 1e-5),
            ("fixed_error", 1e-12),
            ("deflection_error", 0.03),
            ("mid_fibre_error", 0.03),
            ("ccx_builtin_max_relative", 1e-3),
            ("builtin_energy_error", 1e-8),
            ("builtin_force_error", 1e-8),
            ("builtin_moment_error", 1e-8),
        ):
            gates.append(
                SurrogateGateResult(f"tier{i}_{k}", row[k] < tol, row[k], tol).to_dict()
            )
    mesh = {
        k: abs(rows[-1][k] / rows[-2][k] - 1)
        for k in ("mid_deflection_m", "builtin_energy_J")
    }
    for k, v in mesh.items():
        gates.append(SurrogateGateResult("last_mesh_" + k, v < 0.05, v, 0.05).to_dict())
    gates.append(
        SurrogateGateResult(
            "experimental_validation",
            None,
            detail="Line support singularity; no engineering rating",
        ).to_dict()
    )
    files = [p for p in sorted(out.glob("tier*/**/*")) if p.is_file()]
    report = {
        "tiers": rows,
        "last_mesh_change": mesh,
        "gates": gates,
        "decision": "REJECT" if any(g["passed"] is False for g in gates) else "REVIEW",
        "file_sha256": {
            str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files
        },
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    with np.load(out / "tier2" / "fields.npz") as d:
        X = d["coords"]
        faces = d["boundary_faces"]
        disp = -d["native_displacement"][:, 2] * 1e6
    fig = plt.figure(figsize=(10, 4))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    poly = Poly3DCollection(X[faces], linewidths=0, cmap="viridis")
    poly.set_array(disp[faces].mean(1))
    ax.add_collection3d(poly)
    ax.auto_scale_xyz(X[:, 0], X[:, 1], X[:, 2])
    ax.set_box_aspect(np.ptp(X, axis=0))
    ax.set(
        xlabel="x (m)",
        ylabel="y (m)",
        zlabel="z (m)",
        title="Native displacement, undeformed geometry",
    )
    fig.colorbar(poly, ax=ax, shrink=0.6, label="downward displacement (µm)")
    bx = fig.add_subplot(1, 2, 2)
    bx.plot(
        [r["elements"] for r in rows],
        [r["mid_deflection_m"] * 1e6 for r in rows],
        "o-",
        label="native",
    )
    bx.axhline(
        rows[-1]["deflection_reference_m"] * 1e6,
        color="black",
        ls="--",
        label="beam theory",
    )
    bx.set(
        xlabel="C3D8I elements",
        ylabel="Midspan displacement (µm)",
        title="Mesh sensitivity",
    )
    bx.legend()
    fig.tight_layout()
    fig.savefig(out / "beam.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--tier", type=int, choices=(0, 1, 2))
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    if a.summary:
        summarize(a.out)
    elif a.tier is None:
        p.error("provide --tier or --summary")
    else:
        print(json.dumps(native(a.out, a.tier), indent=2))
