"""Sod's shock tube against the exact solution, at four resolutions, and the order the error falls with.

What is measured
----------------
The 1-D Riemann problem of Sod (1978) -- ``(rho, u, p) = (1, 0, 1)`` on the left and ``(0.125, 0, 0.1)`` on the right
of ``x = 0.5``, an ideal gas with ``gamma = 1.4`` -- is run to ``t = 0.2`` by JAX-Fluids on 50, 100, 200 and 400
cells. The last frame is compared with this repository's exact Riemann solution
(:func:`pinneapple_physics.pde_environment.presets.astrophysics.sod_exact_solution`) **at the time the frame stands
at**, not at the case's end time: the solver stops on a save interval, so the last frame of the 50-cell run is at
``t = 0.20193``, and judging a solution against the exact one at a different instant would charge that difference to
the scheme.

The error is the integral ``L1`` norm ``sum |q - q_exact| dx`` -- the norm the truncation error of a finite-volume
scheme lives in. The observed order between two resolutions is ``p = log(e_i / e_{i+1}) / log(n_{i+1} / n_i)``.

What to expect, and why it is not 5
-----------------------------------
The scheme is RK3 in time with WENO5-Z reconstruction and HLLC fluxes, which is fifth order in space on a smooth
solution. Sod is not smooth: it carries a shock, a contact discontinuity and a corner at each end of the rarefaction,
and an ``L1`` norm over a domain containing a discontinuity converges at **first order** however high the order of the
scheme, because the error is dominated by the one or two cells that straddle the jump. A falling ``L1`` with an
observed order near one is the correct answer for this case, not a defect of the solver -- and a study that reported
fifth order here would be reporting a measurement of something else.

Results go to ``benchmarks/jaxfluids/_out/sod_convergence.json`` (git-ignored) and the table is printed.

    python -m benchmarks.jaxfluids.sod_convergence
    python -m benchmarks.jaxfluids.sod_convergence --cells 25 50 100 200 400 --out /tmp/jf_sod
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import Any

from pinneapple_simulation.external_solvers import jaxfluids

DEFAULTCELLS = (50, 100, 200, 400)


def measure(cells: tuple[int, ...], out: Path) -> dict[str, Any]:
    """Run the case at each resolution and record the error against the exact solution and the cost."""
    rows = []
    for count in cells:
        directory = out / f"sod_{count}"
        run = jaxfluids.run_case(directory, cells=count)
        frame = jaxfluids.read_solution(run.newest)
        error = jaxfluids.compare_to_exact(frame)
        rows.append({"cells": int(count),
                     "dx": 1.0 / count,
                     "time": error["time"],
                     "l1_density": error["l1_density"],
                     "l1_velocity": error["l1_velocity"],
                     "l1_pressure": error["l1_pressure"],
                     "wall_seconds": run.seconds,
                     "frames": len(run.solutions)})
        print(f"  {count:4d} cells: L1(rho) = {error['l1_density']:.6e} at t = {error['time']:.6f}, "
              f"{run.seconds:.1f} s", flush=True)
    # the observed order of each pair of consecutive resolutions, from the refinement ratio actually used
    for previous, current in zip(rows, rows[1:], strict=False):
        ratio = current["cells"] / previous["cells"]
        current["observed_order"] = {
            name: math.log(previous[f"l1_{name}"] / current[f"l1_{name}"]) / math.log(ratio)
            for name in ("density", "velocity", "pressure")}
    return {"backend": "jaxfluids", "version": jaxfluids.version(), "problem": "sod", "gamma": jaxfluids.Sod.gamma,
            "end_time": jaxfluids.Sod.end_time, "scheme": "RK3 + WENO5-Z + HLLC",
            "norm": "integral L1 over the domain, exact solution at the frame time", "rows": rows}


def table(measurement: dict[str, Any]) -> str:
    """The result as the markdown table ``RESULTS.md`` carries."""
    lines = ["| cells | dx | frame t | L1(rho) | order | L1(u) | order | L1(p) | order | wall (s) |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]

    def order(row: dict[str, Any], name: str) -> str:
        found = row.get("observed_order")
        return f"{found[name]:.2f}" if found else "--"

    for row in measurement["rows"]:
        lines.append(f"| {row['cells']} | {1.0 / row['cells']:.4f} | {row['time']:.6f} | "
                     f"{row['l1_density']:.3e} | {order(row, 'density')} | "
                     f"{row['l1_velocity']:.3e} | {order(row, 'velocity')} | "
                     f"{row['l1_pressure']:.3e} | {order(row, 'pressure')} | {row['wall_seconds']:.1f} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cells", type=int, nargs="+", default=list(DEFAULTCELLS),
                        help=f"resolutions to run (default: {' '.join(map(str, DEFAULTCELLS))})")
    parser.add_argument("--out", type=Path, default=Path("benchmarks/jaxfluids/_out"),
                        help="where the runs and the JSON go (default: benchmarks/jaxfluids/_out, git-ignored)")
    parser.add_argument("--keep-frames", action="store_true",
                        help="keep the runs' frame directories; by default only the JSON is kept")
    args = parser.parse_args(argv)

    if not jaxfluids.available():
        raise SystemExit(f"jaxfluids is not installed here: {jaxfluids.INSTALL_HINT}")

    args.out.mkdir(parents=True, exist_ok=True)
    measurement = measure(tuple(args.cells), args.out)
    destination = args.out / "sod_convergence.json"
    destination.write_text(json.dumps(measurement, indent=2), encoding="utf-8")
    print()
    print(table(measurement))
    print(f"\nwritten to {destination}")
    if not args.keep_frames:
        for count in args.cells:
            shutil.rmtree(args.out / f"sod_{count}", ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
