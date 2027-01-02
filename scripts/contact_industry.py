"""Illustrative elastic screening cases. Loads are assumptions, not plant data."""

import argparse
import json
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.solid_fem import SolidFEM, box_mesh


def simulate(case, n):
    if case not in ("strip", "liner") or n < 8 or n % 8:
        raise ValueError("Use strip or liner and a multiple of eight")
    strip = case == "strip"
    length, width, thickness, force = (0.4, 0.08, 0.008, 300) if strip else (1., 0.5, 0.02, 10000)
    mesh = box_mesh(length, width, thickness, n, n//4, max(2, n//8))
    fem = SolidFEM(mesh, E=210e9, nu=0.3)
    top = mesh.nodes_on(z=thickness/2)
    if strip:
        fem.fix(mesh.nodes_on(x=0, z=-thickness/2))
        fem.fix(mesh.nodes_on(x=length, z=-thickness/2), dofs=(2,))
        top = top[np.abs(mesh.nodes[top, 0] - length/2) <= length/8 + 1e-12]
    else:
        fem.fix(mesh.nodes_on(x=0)).fix(mesh.nodes_on(x=length))
    result = fem.load_face(top, (0, 0, -force)).solve()
    imbalance = np.linalg.norm(result.reactions.sum(0) - [0, 0, force]) / force
    if not np.isfinite(imbalance) or imbalance > 1e-6:
        raise ValueError("Reaction balance failed")
    return result, dict(nx=n, force_N=force, relative_imbalance=float(imbalance),
                        max_deflection_m=float(np.max(np.abs(result.u[:, 2]))))


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    summary = {}
    for case in ("strip", "liner"):
        rows = []
        for n in (16, 32, 64):
            r, metrics = simulate(case, n)
            rows.append(metrics)
        np.savez(out / f"{case}.npz", points=r.mesh.nodes, cells=r.mesh.elements,
                 displacement=r.u[None])
        summary[case] = rows
    (out / "cases.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    print(run(parser.parse_args().output))
