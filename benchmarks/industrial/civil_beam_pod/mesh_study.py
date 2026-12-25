"""Independent central-case native mesh study; never refits or reselects POD."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from pinneapple_lab.experiments.rom import cantilever

from benchmarks.industrial.civil_beam_pod.run import LOAD, L, full


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    p = [0.21, 0.13, 45.0]
    rows = []
    for mesh in ((15, 2, 3), (30, 3, 6), (60, 6, 12)):
        r = full(p, mesh)
        tip = r["coords"][:, 0] == L
        rows.append(
            {
                "mesh": mesh,
                "elements": len(r["elements"]),
                "tip_displacement_m": float(np.linalg.norm(r["u"][tip, 1:].mean(0))),
                "analytic_tip_error": r["analytic_tip_error"],
                "force": r["force"],
                "moment": r["moment"],
                "energy": r["full_energy"],
            }
        )
        np.savez_compressed(
            out / f"mesh_{mesh[0]}.npz",
            coords=r["coords"],
            elements=r["elements"],
            u=r["u"],
            stress=r["stress"],
            reaction=r["reaction"],
            applied=r["applied"],
        )
        if mesh == (30, 3, 6):
            original = cantilever(*p, L=L, mesh=mesh, F=LOAD)
            rows[-1]["original_lowload_factory_displacement_relative"] = float(
                np.linalg.norm(original.u - r["u"]) / np.linalg.norm(r["u"])
            )
    (out / "mesh_study.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args().out)
