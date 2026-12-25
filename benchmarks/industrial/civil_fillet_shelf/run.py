"""Low-load civil filleted shelf teaching coupon; original high-load case unchanged."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

from pinneapple_simulation.external_solvers.calculix.frd import read_frd
from pinneapple_simulation.external_solvers.calculix.runner import run_ccx
from pinneapple_simulation.external_solvers.calculix.study import (
    FEModel,
    Material,
    Static,
    geo_l_bracket,
)

SIZES = (0.004, 0.0025, 0.0018)


def native(out, size, load=50.0, mesh_source=None):
    """Independent Gmsh geometry reference and ordinary static classroom load."""
    if load not in (25.0, 50.0) or size not in SIZES:
        raise ValueError("Only fixed low-load teaching configuration")
    out.mkdir(parents=True, exist_ok=False)
    a, b, w, t = 0.1, 0.08, 0.04, 0.01
    geo = out / "part.geo"
    geo.write_text(geo_l_bracket(a, b, w, t))
    mesh = out / "part.inp"
    if mesh_source:
        shutil.copyfile(mesh_source, mesh)
    else:
        exe = shutil.which("gmsh")
        if not exe:
            raise RuntimeError("Gmsh unavailable")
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
    m.material = Material("steel", 210e9, 0.3, 7850.0)
    X = m.nodes
    base = m.nodes_where(lambda X: X[:, 2] < 1e-9)
    top = m.nodes_where(lambda X: X[:, 2] > b - 1e-9)
    if not len(base) or not len(top):
        raise ValueError("empty support or load")
    step = Static(fix=[(base, (1, 2, 3))], loads=[(top, (load, 0, 0))])
    (out / "job.inp").write_text(m.deck(step))
    (out / "config.json").write_text(
        json.dumps(
            {
                "geometry": "original schematic L shelf with fillet and hole",
                "size_m": size,
                "load_N": load,
                "E_Pa": 210e9,
                "nu": 0.3,
                "mesh_source": None if mesh_source is None else str(mesh_source),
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
        raise ValueError("native field/node alignment failed")
    u, s, eps, rf = [
        fr.field(k)[order, :d]
        for k, d in (("DISP", 3), ("STRESS", 6), ("TOSTRAIN", 6), ("FORC", 3))
    ]
    if not all(np.isfinite(v).all() for v in (u, s, eps, rf)):
        raise ValueError("nonfinite native field")
    f = np.zeros_like(X)
    f[top, 0] = load / len(top)
    reaction = rf[base].sum(0)
    moment = np.cross(X[base], rf[base]).sum(0) + np.cross(X[top], f[top]).sum(0)
    zc = 0.4 * b
    outer = (
        (abs(X[:, 2] - zc) < 0.004) & (abs(X[:, 1] - w / 2) < 0.006) & (X[:, 0] < 1e-9)
    )
    if not outer.any():
        raise ValueError("empty independent section sample")
    # Compare original broad beam-section approximation, not a stress rating.
    section = float(abs(s[outer, 2]).mean())
    ref = load * (b - zc) * (t / 2) / (w * t**3 / 12)
    result = {
        "nodes": len(X),
        "elements": len(m.elements),
        "element": m.element,
        "mesh_size": size,
        "load_N": load,
        "force_error": float(np.linalg.norm(reaction + [load, 0, 0]) / load),
        "moment_error": float(np.linalg.norm(moment) / (load * b)),
        "fixed_error": float(abs(u[base]).max()),
        "mean_top_displacement_m": float(u[top, 0].mean()),
        "max_displacement_m": float(np.linalg.norm(u, axis=1).max()),
        "section_nodes": int(outer.sum()),
        "section_stress_Pa": section,
        "section_reference_Pa": ref,
        "section_relative_error": float(abs(section / ref - 1)),
        "external_half_work_J": float(0.5 * np.sum(f * u)),
    }
    np.savez_compressed(
        out / "fields.npz",
        coords=X,
        elements=m.elements,
        boundary_faces=m.outward_faces(),
        displacement=u,
        stress=s,
        strain=eps,
        reactions=rf,
        applied=f,
        base=base,
        top=top,
    )
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    return result


def summarize(out):
    """Use only measured fields; native scope, no model or design rating."""
    import hashlib

    import matplotlib

    from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult

    rows = [
        json.loads((out / f"tier{i}" / "metrics.json").read_text()) for i in range(3)
    ]
    half = json.loads((out / "linearity" / "metrics.json").read_text())
    with (
        np.load(out / "tier0" / "fields.npz") as a,
        np.load(out / "linearity" / "fields.npz") as b,
    ):
        if not all(
            np.array_equal(a[k], b[k]) for k in ("coords", "elements", "boundary_faces")
        ):
            raise ValueError("linearity comparison requires identical mesh")
        linear = {
            k: float(np.linalg.norm(a[k] - 2 * b[k]) / np.linalg.norm(a[k]))
            for k in ("displacement", "stress", "strain")
        }
    linear["external_work"] = abs(
        rows[0]["external_half_work_J"] / (4 * half["external_half_work_J"]) - 1
    )
    mesh = {
        k: abs(rows[-1][k] / rows[-2][k] - 1)
        for k in (
            "mean_top_displacement_m",
            "max_displacement_m",
            "section_stress_Pa",
            "external_half_work_J",
        )
    }
    gates = []
    for i, row in enumerate([*rows, half]):
        for key, tol in (
            ("force_error", 1e-4),
            ("moment_error", 1e-4),
            ("fixed_error", 1e-10),
            ("section_relative_error", 0.06),
        ):
            gates.append(
                SurrogateGateResult(
                    f"native_{i}_{key}", row[key] < tol, row[key], tol
                ).to_dict()
            )
    for key, value in linear.items():
        gates.append(
            SurrogateGateResult("linear_" + key, value < 1e-4, value, 1e-4).to_dict()
        )
    for key, value in mesh.items():
        gates.append(
            SurrogateGateResult("mesh_" + key, value < 0.05, value, 0.05).to_dict()
        )
    gates.append(
        SurrogateGateResult(
            "experimental_qualification",
            None,
            detail="No physical experiment or local strength rating",
        ).to_dict()
    )
    files = [
        p
        for p in sorted(out.glob("**/*"))
        if p.is_file() and p.name not in ("report.json", "shelf.png")
    ]
    report = {
        "tiers": rows,
        "half_load": half,
        "linearity": linear,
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
        X = d["coords"] * 1000
        F = d["boundary_faces"]
        u = np.linalg.norm(d["displacement"], axis=1) * 1e6
    fig = plt.figure(figsize=(10, 4.8))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    mesh_plot = Poly3DCollection(X[F], linewidths=0, cmap="viridis")
    mesh_plot.set_array(u[F].mean(1))
    ax.add_collection3d(mesh_plot)
    ax.auto_scale_xyz(X[:, 0], X[:, 1], X[:, 2])
    ax.set_box_aspect(np.ptp(X, axis=0))
    ax.view_init(elev=22, azim=-55)
    ax.set(
        xlabel="x (mm)",
        ylabel="y (mm)",
        zlabel="z (mm)",
        title="Native low-load displacement",
    )
    fig.colorbar(mesh_plot, ax=ax, shrink=0.7, label="displacement (µm)")
    bx = fig.add_subplot(1, 2, 2)
    bx.plot(
        [r["elements"] for r in rows],
        [r["mean_top_displacement_m"] * 1e6 for r in rows],
        "o-",
    )
    bx.set(
        xlabel="C3D10 elements",
        ylabel="Mean top displacement (µm)",
        title="Measured mesh sensitivity",
    )
    bx.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "shelf.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--tier", type=int, choices=(0, 1, 2))
    p.add_argument("--load", type=float, default=50.0)
    p.add_argument("--mesh-source", type=Path)
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    if a.summary:
        summarize(a.out)
    elif a.tier is None:
        p.error("provide --tier or --summary")
    else:
        print(json.dumps(native(a.out, SIZES[a.tier], a.load, a.mesh_source), indent=2))
