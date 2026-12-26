"""Independent measured Darcy friction benchmark from real Delft lab data."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pinneapple_simulation.numerical_solvers.native_laminar_pipe import solve_laminar_pipe

SOURCES = (
    ("tcurve_single-phase_01.txt", "saline water", 0.01000, 0.00001,
     "b81c75db5ad10eb2396ecafac580040a"),
    ("tcurve_single-phase_02.txt", "glycerin", 0.01998, 0.00006,
     "4accf931441813fccbedd9f40d0bb373"),
)
# Predeclared lower-than-transition scope, not selected by residual.
MAX_RE = 1800
LEVELS = (8, 16, 32, 64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    records = []
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    for group, (filename, fluid, diameter, tolerance, md5) in enumerate(SOURCES):
        src = args.data / filename
        if hashlib.md5(src.read_bytes()).hexdigest() != md5:
            raise ValueError("Source mismatch")
        data = np.loadtxt(src, skiprows=3)
        sel = data[(data[:, 0] > 0) & (data[:, 0] < MAX_RE)]
        results = []
        for re, observed in sel:
            for mesh in LEVELS:
                result = solve_laminar_pipe(float(re), mesh)
                rec = {
                    "source_file": filename, "fluid": fluid,
                    "diameter_m": diameter, "diameter_reported_tolerance_m": tolerance,
                    "reynolds": float(re), "cells": mesh, "measured_f": float(observed),
                    "native_f": result.darcy_friction_factor,
                    "relative_momentum_residual": result.relative_momentum_residual,
                    "relative_wall_force_balance": result.relative_wall_force_balance,
                    "relative_work_balance": result.relative_work_balance,
                    "bulk_velocity_dimensionless": result.bulk_velocity_dimensionless,
                }
                rows.append(rec)
                np.savez_compressed(
                    args.out / f"pipe_{group}_{int(re)}_{mesh}.npz",
                    radius_over_diameter=result.radius_over_diameter,
                    radius_m=result.radius_over_diameter * diameter,
                    axial_velocity_over_bulk=result.axial_velocity_over_bulk,
                    pressure_gradient_dimensionless=result.pressure_gradient_dimensionless,
                    darcy_friction_factor=result.darcy_friction_factor,
                    reynolds=re, measured_f=observed,
                )
                if mesh == LEVELS[-1]:
                    results.append(result.darcy_friction_factor)
        pred = np.array(results)
        obs = sel[:, 1]
        recs = [r for r in rows if r["source_file"] == filename]
        medium = np.array([r["native_f"] for r in recs if r["cells"] == LEVELS[-2]])
        record = {
            "fluid": fluid, "source": filename, "n_observations": int(len(sel)),
            "reynolds_range": [float(sel[:,0].min()), float(sel[:,0].max())],
            "mae_f": float(np.mean(np.abs(pred-obs))),
            "rmse_f": float(np.sqrt(np.mean((pred-obs)**2))),
            "relative_l2": float(np.linalg.norm(pred-obs)/np.linalg.norm(obs)),
            "mean_absolute_relative_error": float(np.mean(np.abs((pred-obs)/obs))),
            "mesh_32_to_64_relative_l2": float(np.linalg.norm(medium-pred)/np.linalg.norm(pred)),
        }
        records.append(record)
        ax[0].plot(sel[:,0], obs, "o", color=f"C{group}", label=f"Measured {fluid}")
        ax[0].plot(sel[:,0], pred, "s--", color=f"C{group}", label=f"Native FV {fluid}")
        ax[1].plot(sel[:,0], 100*(pred-obs)/obs, "o-", color=f"C{group}", label=fluid)
    fine = [r for r in rows if r["cells"] == LEVELS[-1]]
    native = np.array([r["native_f"] for r in fine])
    experiment = np.array([r["measured_f"] for r in fine])
    overall = {
        "n_observations": len(fine),
        "n_numerical_solves": len(rows),
        "n_experimental_groups": len(SOURCES),
        "relative_l2": float(np.linalg.norm(native-experiment)/np.linalg.norm(experiment)),
        "mae_f": float(np.mean(np.abs(native-experiment))),
        "rmse_f": float(np.sqrt(np.mean((native-experiment)**2))),
        "mean_absolute_relative_error": float(np.mean(np.abs((native-experiment)/experiment))),
        "max_absolute_relative_error": float(np.max(np.abs((native-experiment)/experiment))),
        "max_momentum_residual": max(r["relative_momentum_residual"] for r in rows),
        "max_wall_balance": max(r["relative_wall_force_balance"] for r in rows),
        "max_work_balance": max(r["relative_work_balance"] for r in rows),
        "groups": records,
    }
    with (args.out / "metrics.json").open("w") as f:
        json.dump(overall, f, indent=2)
    with (args.out / "measured_predicted.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(overall, indent=2))
    ax[0].set(xlabel="Measured Reynolds number", ylabel="Darcy friction factor",
              title="Measured Delft pipe friction vs native annular FV")
    ax[1].axhline(0, color="k", linewidth=.8)
    ax[1].set(xlabel="Measured Reynolds number", ylabel="Signed relative error (%)",
              title="Independent experimental discrepancy")
    for a in ax:
        a.legend(fontsize=8)
        a.grid(alpha=.25)
    fig.suptitle("PINNeAPPle | fully-developed laminar pipe | research scope")
    fig.savefig(args.out / "pipe_comparison.png", dpi=180)


if __name__ == "__main__":
    main()
