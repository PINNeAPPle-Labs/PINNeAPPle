"""Re-executable civilian NC50-inspired native static numerical evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pinneapple_presets.cases.nc50_civil import convergence_metrics, render_fields
from pinneapple_presets.cases.nc50_reference import (
    NC50Config,
    annular_patch,
    build_mesh,
    deck,
    diagnostics,
    run_case,
    screens,
)
from pinneapple_simulation.external_solvers.calculix.native import parse_native_frd
from pinneapple_veriphysics.verify import Check, Report

LEVELS = (("coarse", 12, 4, 2), ("medium", 16, 6, 3), ("fine", 24, 8, 4))
ADDITIONAL = ("interface_refined", 32, 12, 4)


def save_vtk(f, path):
    """Actual undeformed solid mesh with aligned native point fields, SI."""
    n, e = f["nodes"], f["elements"]
    with path.open("w") as fh:
        fh.write(
            "# vtk DataFile Version 3.0\nNC50-inspired civil research specimen (SI)\nASCII\nDATASET UNSTRUCTURED_GRID\n"
        )
        fh.write(f"POINTS {len(n)} double\n")
        np.savetxt(fh, n, fmt="%.12g")
        fh.write(f"CELLS {len(e)} {9 * len(e)}\n")
        np.savetxt(fh, np.column_stack((np.full(len(e), 8), e)), fmt="%d")
        fh.write(f"CELL_TYPES {len(e)}\n")
        np.savetxt(fh, np.full(len(e), 12), fmt="%d")
        fh.write(f"POINT_DATA {len(n)}\nVECTORS displacement_m double\n")
        np.savetxt(fh, f["displacement"], fmt="%.12g")
        for name, val in (
            ("von_mises_pa", f["von_mises"]),
            ("contact_pressure_pa", f["contact"][:, 3]),
        ):
            fh.write(f"SCALARS {name} double 1\nLOOKUP_TABLE default\n")
            np.savetxt(fh, val, fmt="%.12g")
        fh.write(f"CELL_DATA {len(e)}\nSCALARS region int 1\nLOOKUP_TABLE default\n")
        np.savetxt(fh, f["regions"], fmt="%d")


def verify_native_hashes(folder):
    """Fail closed on mismatched native archive hash."""
    manifest = json.loads((folder / "run.json").read_text())
    if manifest.get("status") != "completed":
        raise ValueError("Native run manifest is not completed")
    for name in ("job.inp", "job.frd", "job.dat", "job.sta", "solver.log"):
        source = folder / name
        expected = (
            manifest["input_sha256"] if name == "job.inp" else manifest["artifact_sha256"]
        ).get(name)
        if not expected or hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Native archive hash mismatch: {name}")


def verify_replay(c, folder):
    """Verify both raw hashes and the regenerated contact deck."""
    verify_native_hashes(folder)
    mesh = build_mesh(c)
    if (folder / "job.inp").read_bytes() != deck(c, mesh).encode("ascii"):
        raise ValueError("Replay configuration differs from original native deck")
    return mesh


def campaign(out, replay=False, extra=False):
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    checks = []
    levels = list(LEVELS) + ([ADDITIONAL] if extra else [])
    last_fields = None
    failures = []
    for label, a, b, d in levels:
        c = NC50Config(sectors=a, cells_per_pitch=b, radial_cells=d)
        folder = out / label
        try:
            if replay:
                m = verify_replay(c, folder)
                frd = parse_native_frd((folder / "job.frd").read_bytes())
            else:
                m, r = run_case(c, folder)
                frd = r.frd
            o, f = diagnostics(c, m, frd, folder / "job.dat")
            (folder / "metrics.json").write_text(json.dumps(o, indent=2))
            (folder / "config.json").write_text(json.dumps(asdict(c), indent=2))
            np.savez_compressed(folder / "fields.npz", **f)
            rows.append({"label": label, **o})
            last_fields = f
            for k, ok, value, limit in screens(o):
                checks.append(Check(label + "." + k, "passed" if ok else "failed", value, limit))
        except (RuntimeError, ValueError, OSError, KeyError, subprocess.TimeoutExpired) as exc:
            failures.append({"label": label, "error": str(exc)})
            checks.append(Check(label + ".native_result", "failed", detail=str(exc)))
    base_rows = [r for r in rows if r["label"] in {x[0] for x in LEVELS}]
    conv = convergence_metrics(base_rows) if len(base_rows) == 3 else None
    if conv:
        for k, value in conv["relative_changes"].items():
            checks.append(
                Check("three_mesh." + k, "passed" if value <= 0.05 else "failed", value, 0.05)
            )
    else:
        checks.append(Check("three_mesh", "not run", detail="Missing native mesh solution"))
    additional = None
    if extra and len(rows) == 4:
        additional = convergence_metrics(rows[-2:])
        for k, value in additional["relative_changes"].items():
            checks.append(
                Check(
                    "additional_interface." + k,
                    "passed" if value <= 0.05 else "failed",
                    value,
                    0.05,
                )
            )
    elif extra:
        checks.append(Check("additional_interface", "not run", detail="Missing fourth result"))
    if replay:
        verify_native_hashes(out / "patch")
        patch = json.loads((out / "patch/metrics.json").read_text())
    else:
        patch = annular_patch(NC50Config(), out / "patch")
        (out / "patch/metrics.json").write_text(json.dumps(patch, indent=2))
    for k in ("force_relative", "displacement_relative", "energy_relative"):
        checks.append(
            Check("annular_patch." + k, "passed" if patch[k] <= 1e-5 else "failed", patch[k], 1e-5)
        )
    checks.append(
        Check(
            "actual_API_connection_validation",
            "not run",
            detail="No licensed CAD/gauge or experimental data; representative geometry only.",
        )
    )
    checks.append(
        Check(
            "surrogate_training",
            "not run",
            detail="Mesh levels are sensitivity runs of one specimen, not independent training designs.",
        )
    )
    report = {
        "status": "REJECT" if any(c.status == "failed" for c in checks) else "REVIEW",
        "scope": "Numerical contact reference only; not API, industrial or operational qualification",
        "three_mesh": conv,
        "additional_interface": additional,
        "rows": rows,
        "failed_runs": failures,
        "annular_patch": patch,
        "verification": Report("evaluation", checks).to_dict(),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    if last_fields is not None:
        render_fields(last_fields, out)
        save_vtk(last_fields, out / "nc50_native_mesh.vtk")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--replay", action="store_true", help="Reaudit this campaign's actual native files"
    )
    p.add_argument("--extra", action="store_true")
    a = p.parse_args()
    print(json.dumps(campaign(a.out, a.replay, a.extra), indent=2))
