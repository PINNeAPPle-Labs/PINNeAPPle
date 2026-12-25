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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--tier", required=True, type=int, choices=(0, 1, 2))
    p.add_argument("--load", type=float, default=50.0)
    p.add_argument("--mesh-source", type=Path)
    a = p.parse_args()
    print(json.dumps(native(a.out, SIZES[a.tier], a.load, a.mesh_source), indent=2))
