"""Actual original civil laminar lab case at its fixed Re=500, plus two coarser grids.

Reuses the original geometry factory and native solver setup; no new physical
or learned model, no industrial qualification.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np

from pinneapple_data.cae.foam import read_boundary_values
from pinneapple_lab.experiments.pipes import PipeFlow, _flow
from pinneapple_simulation.numerical_solvers.external_flow import CaseFields
from pinneapple_simulation.numerical_solvers.internal_flow import _project

TIERS = ((4, 5, 0.4), (6, 8, 0.26666666666666666), (8, 10, 0.2))


def phi_internal(text, n):
    m = re.search(
        r"internalField\s+nonuniform\s+List<scalar>\s*(\d+)\s*\((.*?)\)\s*;",
        text,
        re.DOTALL,
    )
    if m:
        values = np.fromstring(m[2], sep=" ")
        if len(values) != n or int(m[1]) != n:
            raise ValueError("native phi count mismatch")
        return values
    m = re.search(r"internalField\s+uniform\s+([^;]+);", text)
    if not m:
        raise ValueError("native phi missing")
    return np.full(n, float(m[1]))


def run_tier(out, tier):
    if out.exists():
        raise FileExistsError(out)
    original = _flow("laminar_pipe", dict(PipeFlow.params))
    nc, nr, dx = TIERS[tier]
    flow = replace(original, n_core=nc, n_radial=nr, axial_cell_D=dx)
    if tier == 2 and (flow.n_core, flow.n_radial, flow.axial_cell_D) != (
        original.n_core,
        original.n_radial,
        original.axial_cell_D,
    ):
        raise ValueError("original default mesh changed")
    out = out.resolve()
    flow.write(str(out), procs=1)
    (out / "settings.json").write_text(
        json.dumps(
            {
                "tier": tier,
                "n_core": nc,
                "n_radial": nr,
                "axial_cell_D": dx,
                "D": flow.route.D,
                "Re": flow.Re,
                "U": flow.U,
                "nu": flow.nu,
                "inlet": flow.inlet,
                "segments": flow.route.segments,
                "iterations": flow.iterations,
                "exact_default": tier == 2,
            },
            indent=2,
        )
    )
    for cmd in ("blockMesh", "checkMesh", "simpleFoam"):
        if cmd == "simpleFoam":
            flow._inlet_values(str(out))
        with (out / f"log.{cmd}").open("w") as log:
            subprocess.run(
                [cmd, "-case", str(out)],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=300,
            )
    cf = CaseFields(str(out))
    mesh = cf.mesh.poly
    phi = (out / cf.time / "phi").read_bytes()
    bphi = read_boundary_values(phi, cf.mesh, 1, strict=True).ravel()
    iphi = phi_internal(phi.decode("ascii"), mesh.n_internal)
    all_phi = np.r_[iphi, bphi]
    if len(all_phi) != mesh.n_faces or not np.isfinite(all_phi).all():
        raise ValueError("native face flux missing")
    sums = np.zeros(cf.n_cells)
    np.add.at(sums, mesh.owner, all_phi)
    np.add.at(sums, mesh.neighbour[: mesh.n_internal], -iphi)
    patches = {}
    ubc = read_boundary_values(
        (out / cf.time / "U").read_bytes(), cf.mesh, 3, strict=True
    )
    for patch in cf.patches():
        off = patch["startFace"] - mesh.n_internal
        end = off + patch["nFaces"]
        patches[patch["name"]] = float(bphi[off:end].sum())
        if patch["name"] == "wall":
            wall_speed = float(np.linalg.norm(ubc[off:end], axis=1).max())
    q = abs(patches["inlet"])
    s, rad, uax = _project(cf.cg["centres"], flow.route.stations(), cf.U)
    D = flow.route.D
    U = flow.U
    nu = flow.nu
    exact_u = 2 * U * (1 - (rad / (D / 2)) ** 2)
    compare = (s > 3 * D) & (s < 17 * D)
    volume = np.abs(cf.cg["volumes"])
    l2 = np.sqrt(
        np.sum(volume[compare] * (uax[compare] - exact_u[compare]) ** 2)
        / np.sum(volume[compare] * exact_u[compare] ** 2)
    )
    grad = -np.polyfit(s[compare], cf.p[compare], 1, w=np.sqrt(volume[compare]))[0]
    grad_reference = 32 * nu * U / D**2
    res = flow.read(str(out), n_lines=0)
    f = res.friction_factor(3, 17)
    prof = res.profiles["0.5"]
    metric = {
        "tier": tier,
        "exact_default": tier == 2,
        "cells": cf.n_cells,
        "iterations": int(float(cf.time)),
        "converged": "SIMPLE solution converged"
        in (out / "log.simpleFoam").read_text(),
        "mesh_ok": "Mesh OK." in (out / "log.checkMesh").read_text(),
        "flow_m3_s": q,
        "flow_relative_error": abs(q / (np.pi * (D / 2) ** 2 * U) - 1),
        "global_flux_error": abs(sum(patches.values())) / q,
        "local_flux_error": float(np.max(abs(sums)) / q),
        "wall_speed": wall_speed,
        "velocity_relative_l2": float(l2),
        "gradient": float(grad),
        "gradient_reference": grad_reference,
        "gradient_relative_error": float(abs(grad / grad_reference - 1)),
        "friction_factor": float(f),
        "friction_reference": 64 / flow.Re,
        "friction_relative_error": float(abs(f / (64 / flow.Re) - 1)),
        "centreline_speed_over_U": float(np.asarray(prof[1]).max()),
        "bulk_section_error": float(
            np.max(
                abs(
                    res.sections["u_mean"][
                        ((res.sections["s"] > D) & (res.sections["s"] < 19 * D))
                    ]
                    / U
                    - 1
                )
            )
        ),
    }
    (out / "metrics.json").write_text(json.dumps(metric, indent=2))
    np.savez_compressed(
        out / "fields.npz",
        centers=cf.cg["centres"],
        volumes=volume,
        U=cf.U,
        p=cf.p,
        phi=all_phi,
        s=s,
        radius=rad,
        axial=uax,
        exact_axial=exact_u,
    )
    return metric


def summarize(out):
    """Summarize measured native results, preserving all coarse failures."""
    import hashlib

    import matplotlib

    from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult

    rows = [
        json.loads((out / f"tier{i}" / "metrics.json").read_text()) for i in range(3)
    ]
    gates = []
    for r in rows:
        for name, value, tol in (
            ("friction", r["friction_relative_error"], 0.04),
            ("centreline", abs(r["centreline_speed_over_U"] / 2 - 1), 0.02),
            ("bulk", r["bulk_section_error"], 0.03),
            ("global_flux", r["global_flux_error"], 1e-8),
            ("local_flux", r["local_flux_error"], 1e-7),
        ):
            gates.append(
                SurrogateGateResult(
                    f"tier{r['tier']}_{name}", value < tol, value, tol
                ).to_dict()
            )
    gates.append(
        SurrogateGateResult(
            "experimental_validation", None, detail="Analytical laminar control only"
        ).to_dict()
    )
    files = [p for p in sorted(out.glob("tier*/**/*")) if p.is_file()]
    report = {
        "tiers": rows,
        "gates": gates,
        "decision": "REVIEW",
        "original_default_analytic_screens_pass": all(
            g["passed"] for g in gates if g["check_id"].startswith("tier2_")
        ),
        "file_sha256": {
            str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files
        },
        "scope": "Same original analytical laminar reference, serial native SIMPLE and three spatial grids; no experiment and no new surrogate.",
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    with np.load(out / "tier2" / "fields.npz") as d:
        m = abs(d["s"] - 0.5) < 0.03
        axes[0].scatter(
            d["radius"][m] / 0.025,
            d["axial"][m] / 0.01,
            s=2,
            alpha=0.5,
            label="native default",
        )
        x = np.linspace(0, 1, 100)
        axes[0].plot(x, 2 * (1 - x * x), color="black", label="analytic")
        axes[0].set(xlabel="r/R", ylabel="u/U", title="Re500 default radial profile")
        axes[0].legend(fontsize=7)
        axes[1].scatter(d["s"] / 0.05, d["p"], s=1, alpha=0.3)
        axes[1].set(xlabel="x/D", ylabel="kinematic pressure", title="Native pressure")
    for label, key in (
        ("friction", "friction_relative_error"),
        ("profile", "velocity_relative_l2"),
        ("flow", "flow_relative_error"),
    ):
        axes[2].loglog(
            [r["cells"] for r in rows], [r[key] for r in rows], "o-", label=label
        )
    axes[2].set(
        xlabel="Native cells", ylabel="Relative error", title="Mesh sensitivity"
    )
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "pipe.png", dpi=150)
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
        print(json.dumps(run_tier(a.out, a.tier), indent=2))
