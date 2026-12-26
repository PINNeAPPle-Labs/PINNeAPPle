"""Native civil laminar water-pipe verification; no experiment or ML claim.

Run with OpenFOAM runtime configured (FOAM_BASHRC). The procedural NumPy
CAD stand-in is explicitly selected, so this does not validate FreeCAD.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pinneapple_simulation.pipelines.freecad_openfoam import Sweep
from pinneapple_simulation.pipelines.freecad_openfoam.post import CaseResult
from pinneapple_simulation.pipelines.freecad_openfoam.studies import heated_pipe

LEVELS = (8, 12, 16)


def analyze(root: Path, *, run: bool) -> dict:
    records = []
    for level in LEVELS:
        path = root / f"heated_pipe_{level}"
        spec = heated_pipe(level, backend="fake", procs=1)
        sweep = Sweep(spec, [{}], path)
        rows = sweep.run() if run else sweep.table()
        row, = rows
        if row["state"] != "passed":
            records.append({"level": level, "state": row["state"]})
            continue
        res = CaseResult(path / "cases/c000/case/case", "T")
        x, y, z = res.fv.C.T
        # Fixed physical developed window, far from the imposed inlet and
        # outlet, and no optimization on the observed results.
        selected = (x >= 0.09) & (x <= 0.13)
        r = np.hypot(y[selected], z[selected])
        radius, speed, rho, nu = .005, .01, 1000., 1e-6
        truth = 2 * speed * (1 - (r / radius)**2)
        weight = res.fv.V[selected]
        vel_error = np.sqrt(np.sum(weight * (res.U[selected, 0] - truth)**2) /
                            np.sum(weight * truth**2))
        # Bulk volume-weighted linear regression of native pressure (kinematic p).
        xs = x[selected]
        ps = rho * res.p[selected]
        xmean, pmean = np.average(xs, weights=weight), np.average(ps, weights=weight)
        gradient = -np.sum(weight * (xs - xmean) * (ps - pmean)) / np.sum(weight * (xs - xmean)**2)
        exact_gradient = 8 * rho * nu * speed / radius**2
        records.append({"level": level, "state": "passed", "cells": row["cells"],
                        "Nu": row["Nu_m"], "Nu_reference": row["ref_Nu_reference"],
                        "Nu_relative_error": row["ref_Nu_error"], "dp_total_pa": row["dp_total_pa"],
                        "global_flux_relative_error": row["native_global_flux_relative_error"],
                        "cell_flux_l1_relative_error": row["native_cell_flux_l1_relative_error"],
                        "developed_velocity_rel_l2": float(vel_error),
                        "developed_pressure_gradient_pa_per_m": float(gradient),
                        "developed_pressure_gradient_ref_pa_per_m": exact_gradient,
                        "developed_gradient_rel_error": float(abs(gradient-exact_gradient)/exact_gradient),
                        "case_sha256": row["case_sha256"], "geometry_group": row["geometry_group"]})
    result = {"scope": "native OpenFOAM, procedural CAD, constant-property water, passive scalar; "
                       "no experimental qualification, no physical LPM trained",
              "study": records, "qualification": "not_qualified", "deployment_authorized": False}
    if all(r["state"] == "passed" for r in records):
        medium, fine = records[-2:]
        result["medium_to_fine_relative_change"] = {
            key: abs(fine[key]-medium[key])/abs(fine[key])
            for key in ("Nu", "dp_total_pa", "developed_pressure_gradient_pa_per_m")}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    report = analyze(args.folder.resolve(), run=not args.analyze_only)
    out = args.folder / "civil_cfd_refinement.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
