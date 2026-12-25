"""Fixed civil road-car native LBM transient audit; not a road aero validation."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from pinneapple_simulation.numerical_solvers.lbm_tunnel import WindTunnelLBM
from pinneapple_simulation.pipelines.cinematic_flow.cases import build
from pinneapple_simulation.pipelines.cinematic_flow.solve import (
    plan_tunnel,
    q_criterion,
    voxelize,
)

LEVELS = (16, 24, 32)
RE = 100.0
U = 0.08


def periodic_control():
    solver = WindTunnelLBM(
        (10, 8, 6),
        nu=0.02,
        u_in=(U, 0, 0),
        faces={k: "periodic" for k in WindTunnelLBM.FACES},
    )
    initial = solver.fields()
    solver.run(20)
    final = solver.fields()
    return {
        "mass_relative": float(
            abs(
                final["rho"].sum(dtype=np.float64)
                - initial["rho"].sum(dtype=np.float64)
            )
            / initial["rho"].sum(dtype=np.float64)
        ),
        "velocity_max_absolute": float(np.max(abs(final["u"] - initial["u"]))),
    }


def native(out, level):
    if level not in LEVELS:
        raise ValueError("fixed educational grid only")
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    case = build("carro")
    steps = round(level / U)  # one body-length convective age, not developed wake
    plan = plan_tunnel(case, cells_per_length=level, steps=steps, u_lattice=U, re=RE)
    mask = voxelize(case, plan)
    if not mask.any():
        raise ValueError("original body not resolved")
    faces = {
        "x-": "inlet",
        "x+": "outlet",
        "y-": "wall",
        "y+": "wall",
        "z+": "wall",
        "z-": "moving",
    }
    solver = WindTunnelLBM(
        plan.shape,
        nu=plan.nu,
        u_in=(U, 0, 0),
        smagorinsky=0.14,
        device="cpu",
        faces=faces,
    )
    solver.add_solid(mask)
    fluid = ~solver._all_solid

    def mass(f):
        return float(f[:, fluid].sum(dtype=torch.float64))

    initial = mass(solver._load())
    boundary_delta = []
    orig = solver._boundaries

    def measured_boundary(f):
        before = mass(f)
        orig(f)
        boundary_delta.append(mass(f) - before)

    # Only observe the existing exact boundary reset, never change its values.
    solver._boundaries = measured_boundary
    t = time.perf_counter()
    snapshots = []
    for mark in (steps // 2, steps):
        solver.run(mark - solver.t)
        result = solver.fields()
        if not all(np.isfinite(result[k]).all() for k in ("rho", "u")):
            raise RuntimeError("native lattice state nonfinite")
        rho, u = result["rho"], result["u"]
        speed = np.linalg.norm(u, axis=0) / U
        q = q_criterion(u, plan.dx) * (plan.dx / U) ** 2
        np.savez_compressed(
            out / f"step_{mark}.npz",
            rho=rho,
            u=u,
            speed_ratio=speed,
            q_normalized=q,
            flags=result["flags"],
            body_mask=mask,
        )
        snapshots.append({"step": mark, "mass": mass(solver._load())})
    final = mass(solver._load())
    # Open boundary cells reset populations; record this measured mass change
    # separately from collision/streaming/moving-wall and FP residual.
    boundary = float(sum(boundary_delta))
    mass_residual = abs(final - initial - boundary) / initial
    fmask = result["flags"] == 0
    flux_in = float(np.sum((rho * u[0])[0][fmask[0]], dtype=np.float64))
    flux_out = float(np.sum((rho * u[0])[-1][fmask[-1]], dtype=np.float64))
    _lo, hi = case.bounds
    coords = [
        plan.origin[j] + (np.arange(plan.shape[j]) + 0.5) * plan.dx for j in range(3)
    ]
    region = (
        (coords[0][:, None, None] > hi[0])
        & (coords[0][:, None, None] < hi[0] + 0.5 * case.length)
        & fmask
    )
    metric = {
        "level": level,
        "shape": plan.shape,
        "cells": plan.cells,
        "body_cells": int(mask.sum()),
        "body_voxel_volume_m3": float(mask.sum() * plan.dx**3),
        "steps": steps,
        "convective_age": steps * U / level,
        "lattice_Re": plan.re,
        "lattice_nu": plan.nu,
        "max_mach": float(speed[fmask].max() * U * np.sqrt(3)),
        "rho_range": [float(rho[fmask].min()), float(rho[fmask].max())],
        "solid_speed_max": float(speed[mask].max()),
        "initial_fluid_population_mass": initial,
        "final_fluid_population_mass": final,
        "open_boundary_population_reset_delta": boundary,
        "nonboundary_mass_residual": mass_residual,
        "axial_flux_in_proxy": flux_in,
        "axial_flux_out_proxy": flux_out,
        "axial_flux_proxy_relative_difference": abs(flux_in - flux_out) / abs(flux_in),
        "near_wake_speed_mean_ratio": float(speed[region].mean()),
        "seconds": time.perf_counter() - t,
        "periodic_control": periodic_control(),
        "origin": list(map(float, plan.origin)),
        "dx_m": plan.dx,
        "snapshots": snapshots,
    }
    (out / "metrics.json").write_text(json.dumps(metric, indent=2))
    np.savez_compressed(
        out / "boundary_population_delta.npz", delta=np.asarray(boundary_delta)
    )
    geometry = {
        k + "_" + suffix: v
        for k, (verts, fs) in case.bodies.items()
        for suffix, v in (("vertices", verts), ("faces", fs))
    }
    np.savez_compressed(out / "original_geometry.npz", **geometry)
    (out / "settings.json").write_text(
        json.dumps(
            {
                "plan": asdict(plan),
                "faces": faces,
                "solver": "native WindTunnelLBM D3Q19 SRT fp32 Smagorinsky .14",
                "scope": "fixed road-car transient low lattice Re, no real road Reynolds equivalence",
            },
            indent=2,
        )
    )
    return metric


def summarize(out):
    import hashlib

    import matplotlib

    from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult

    rows = [
        json.loads((out / f"level{k}" / "metrics.json").read_text()) for k in LEVELS
    ]
    gates = []
    for row in rows:
        for key, val, tol in (
            ("mass_bookkeeping", row["nonboundary_mass_residual"], 1e-4),
            ("periodic_mass", row["periodic_control"]["mass_relative"], 1e-5),
            ("solid_mask", row["solid_speed_max"], 1e-8),
            ("low_compressibility", max(abs(np.asarray(row["rho_range"]) - 1)), 0.05),
            ("steady_flux_proxy", row["axial_flux_proxy_relative_difference"], 0.05),
        ):
            gates.append(
                SurrogateGateResult(
                    f"level{row['level']}_{key}", bool(val < tol), float(val), tol
                ).to_dict()
            )
    sensitivity = {
        k: abs(rows[-1][k] / rows[-2][k] - 1)
        for k in ("body_voxel_volume_m3", "near_wake_speed_mean_ratio")
    }
    for k, v in sensitivity.items():
        gates.append(SurrogateGateResult("mesh_" + k, v < 0.05, v, 0.05).to_dict())
    gates.append(
        SurrogateGateResult(
            "experimental_validation",
            None,
            detail="Coarse transient, no physical road validation or movie",
        ).to_dict()
    )
    files = [p for p in sorted(out.glob("level*/**/*")) if p.is_file()]
    report = {
        "levels": rows,
        "last_grid_sensitivity": sensitivity,
        "gates": gates,
        "decision": "REJECT" if any(g["passed"] is False for g in gates) else "REVIEW",
        "file_sha256": {
            str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files
        },
        "scope": "Low lattice-Re transient, numerical diagnostic screens only, no real road or steady qualification.",
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    r = rows[-1]
    with np.load(out / "level32" / "step_400.npz") as d:
        speed = d["speed_ratio"]
        mask = d["body_mask"]
        q = d["q_normalized"]
    fig = plt.figure(figsize=(12, 6))
    ax = fig.add_subplot(2, 2, 1, projection="3d")
    with np.load(out / "level32" / "original_geometry.npz") as g:
        for key, color in (("body", "steelblue"), ("wheels", "black")):
            V = g[key + "_vertices"]
            F = g[key + "_faces"]
            ax.add_collection3d(
                Poly3DCollection(V[F], facecolor=color, linewidths=0, alpha=0.8)
            )
        allv = np.vstack([g["body_vertices"], g["wheels_vertices"]])
        ax.auto_scale_xyz(allv[:, 0], allv[:, 1], allv[:, 2])
        ax.set_box_aspect(np.ptp(allv, axis=0))
    ax.set_title("Original closed civil geometry")
    ax.set(xlabel="x (m)", ylabel="y (m)", zlabel="z (m)")
    origin = r["origin"]
    dx = r["dx_m"]
    mid = speed.shape[1] // 2
    extent = [
        origin[0],
        origin[0] + speed.shape[0] * dx,
        origin[2],
        origin[2] + speed.shape[2] * dx,
    ]
    for j, field, label, cmap in (
        (2, speed, "Native speed / imposed U", "viridis"),
        (3, q, "Native normalized Q-criterion", "coolwarm"),
    ):
        bx = fig.add_subplot(2, 2, j)
        sl = np.ma.masked_where(mask[:, mid, :], field[:, mid, :])
        im = bx.imshow(sl.T, origin="lower", extent=extent, aspect="equal", cmap=cmap)
        bx.contour(
            mask[:, mid, :].T.astype(float),
            levels=[0.5],
            origin="lower",
            extent=extent,
            colors="black",
            linewidths=0.6,
        )
        bx.set(title=label, xlabel="x (m)", ylabel="z (m)")
        fig.colorbar(im, ax=bx, shrink=0.7)
    cx = fig.add_subplot(2, 2, 4)
    cx.plot(LEVELS, [v["near_wake_speed_mean_ratio"] for v in rows], "o-")
    cx.set(
        xlabel="Cells per car length",
        ylabel="Near-wake mean speed ratio",
        title="Unconverged grid sensitivity",
    )
    fig.suptitle(
        "Actual native fields — transient diagnostic, REJECT (not road validated)"
    )
    fig.tight_layout()
    fig.savefig(out / "carro.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--level", type=int, choices=LEVELS)
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    if a.summary:
        summarize(a.out)
    elif a.level is None:
        p.error("provide --level or --summary")
    else:
        print(json.dumps(native(a.out, a.level), indent=2))
