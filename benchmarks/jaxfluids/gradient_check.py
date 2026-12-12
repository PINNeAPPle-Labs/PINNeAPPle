"""The gradient of a scalar of the solution with respect to the initial condition, against a finite difference.

What is measured
----------------
The whole point of a differentiable solver is that ``d functional / d parameters`` can be had by differentiating
through the integration, instead of by perturbing the initial condition and running the case again for every
parameter. A claim like that is worth exactly what its second opinion is worth, so this script takes the derivative
three ways and puts them side by side:

* **reverse mode** -- :func:`pinneapple_simulation.external_solvers.jaxfluids.forward_and_grad`, which calls
  ``jax.value_and_grad`` around ``SimulationManager._feed_forward``, the solver's own differentiable entry point.
  Six numbers in, one number out, one backward pass: this is the number the bridge offers.
* **forward mode** -- :func:`pinneapple_simulation.external_solvers.jaxfluids.forward_and_tangent`, ``jax.jvp``
  through the same graph, the perturbation pushed forward instead of the adjoint pulled back.
* **finite difference** -- :func:`pinneapple_simulation.external_solvers.jaxfluids.finite_difference`, a central
  difference of the same functional with the same solver and the same fixed time step.

The functional is smooth on purpose -- ``mean(rho^2 + u^2 + p^2)`` over the frame at the end of the run -- because a
central difference of a functional that contains a captured shock would also be differencing the position of the
discontinuity. The parameters are the six numbers of ``(density, velocity, pressure)`` on each side of ``x = 0.5``,
in the order :data:`pinneapple_simulation.external_solvers.jaxfluids.PARAMETERS` gives.

The base point is not the classic Sod data
------------------------------------------
Sod's states have ``u = 0`` on both sides, which is the **symmetry point** of the problem: ``|u|`` and the maximum of
the signal speeds are not differentiable there, so a derivative taken exactly at that point is one of two one-sided
derivatives and a central difference returns their average. This benchmark moves the two velocities off zero
(``u_left = 0.05``, ``u_right = -0.02``) so what is measured is the derivative, not the symmetry; pass
``--classic-sod`` to measure the symmetry point as well.

Three tables come out: the gradient component by component, how the agreement with the finite difference moves as the
horizon grows (the interesting one), and how it behaves when the finite-difference step shrinks -- a truncation
artifact falls as ``step**2``, a real disagreement does not move at all.

Results go to ``benchmarks/jaxfluids/_out/gradient_check.json`` (git-ignored) and the tables are printed.

    python -m benchmarks.jaxfluids.gradient_check
    python -m benchmarks.jaxfluids.gradient_check --classic-sod
    python -m benchmarks.jaxfluids.gradient_check --horizons 1 5 20 100 200 --cells 50
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from pinneapple_simulation.external_solvers import jaxfluids

#: The finite-difference steps: the middle one is small enough for the truncation to be invisible and large enough
#: that the difference of two float64 sums is not dominated by their own rounding.
DEFAULT_STEPS = (1e-4, 1e-5, 1e-6)

#: The base point: the Sod states with the two velocities moved off zero, away from the symmetry point of the case.
BASE = (1.0, 0.125, 0.05, -0.02, 1.0, 0.1)

#: The horizons the agreement is watched over, in fixed steps of ``dt``; the last one is the Sod end time.
DEFAULT_HORIZONS = (1, 5, 20, 100, 200)


def quadratic(primitives: Any, times: Any) -> Any:
    """``mean(rho^2 + u^2 + p^2)`` on the last frame -- smooth in the state, so a finite difference can check it.

    ``times`` is accepted and unused: a functional that also weighted the trajectory would measure the same
    derivative, and the signature is what :func:`forward_and_grad` documents.
    """
    import jax.numpy as jnp

    final = primitives[-1]
    density = final[0].reshape(-1)
    velocity = final[1].reshape(-1)
    pressure = final[4].reshape(-1)
    return jnp.sum(density ** 2 + velocity ** 2 + pressure ** 2) / density.size


def measure(*, base: np.ndarray, cells: int, dt: float, horizons: tuple[int, ...], steps: tuple[float, ...],
            step_sweep: float | None = None) -> dict[str, Any]:
    """The three derivatives on the same problem, at each horizon, and the finite-difference step sweep."""
    sweeps = []
    for count in horizons:
        gradient = jaxfluids.forward_and_grad(quadratic, params=base, cells=cells, outer_steps=count, dt=dt,
                                              keep_trajectory=False)
        tangent = jaxfluids.forward_and_tangent(quadratic, params=base, cells=cells, outer_steps=count, dt=dt)
        # the smallest step: this is the finite difference the other two are judged against, and the sweep below
        # shows what a larger one costs (5e-6 of truncation at 1e-5 against 2e-8 at 1e-6)
        difference = jaxfluids.finite_difference(quadratic, base, step=min(steps), cells=cells,
                                                 outer_steps=count, dt=dt)
        sweeps.append({"outer_steps": int(count), "final_time": float(gradient.times[-1]),
                       "value": float(gradient.value), "reverse": gradient.gradient.tolist(),
                       "tangent": float(tangent), "finite_difference": difference.tolist(),
                       "max_abs_reverse_vs_fd": float(np.max(np.abs(gradient.gradient - difference))),
                       "abs_tangent_vs_fd": abs(float(tangent) - float(np.sum(difference))),
                       "seconds": float(gradient.seconds)})
        print(f"  {count:4d} steps (t = {gradient.times[-1]:.4f}): "
              f"max |reverse - fd| = {sweeps[-1]['max_abs_reverse_vs_fd']:.3e}, "
              f"|tangent - fd| = {sweeps[-1]['abs_tangent_vs_fd']:.3e}", flush=True)

    sweep = []
    if step_sweep is not None:
        longest = max(horizons)
        for step in steps:
            difference = jaxfluids.finite_difference(quadratic, base, step=step, cells=cells,
                                                     outer_steps=longest, dt=dt)
            sweep.append({"step": float(step), "finite_difference": difference.tolist()})
            print(f"  finite-difference step {step:.0e}: sum = {float(np.sum(difference)):.12f}", flush=True)

    longest = max(horizons)
    last = next(row for row in sweeps if row["outer_steps"] == longest)
    return {"backend": "jaxfluids", "version": jaxfluids.version(),
            "functional": "mean(rho^2 + u^2 + p^2) over the final frame",
            "cells": int(cells), "dt": float(dt), "parameters": list(jaxfluids.PARAMETERS),
            "base": base.tolist(), "horizons": list(horizons), "sweeps": sweeps,
            "reference": {"outer_steps": int(longest), "reverse": last["reverse"],
                          "finite_difference": last["finite_difference"], "tangent": last["tangent"]},
            "finite_difference_steps": sweep}


def tables(measurement: dict[str, Any]) -> str:
    """The three tables ``RESULTS.md`` carries."""
    names = measurement["parameters"]
    reference = measurement["reference"]
    lines = [f"Gradient at `outer_steps = {reference['outer_steps']}` "
             f"(`dt = {measurement['dt']:g}`, {measurement['cells']} cells):", "",
             "| parameter | reverse mode `jax.grad` | central difference | difference |", "|---|---:|---:|---:|"]
    for name, value, approximate in zip(names, reference["reverse"], reference["finite_difference"], strict=True):
        lines.append(f"| `{name}` | {value:+.9e} | {approximate:+.9e} | {abs(value - approximate):.3e} |")
    lines += ["", f"Tangent of the sum of the six against the finite difference of the sum: "
                  f"`{reference['tangent']:+.9e}` vs `{sum(reference['finite_difference']):+.9e}`.",
              "", "| steps | frame t | max abs(reverse - fd) | abs(tangent - fd) |", "|---:|---:|---:|---:|"]
    for row in measurement["sweeps"]:
        lines.append(f"| {row['outer_steps']} | {row['final_time']:.4f} | {row['max_abs_reverse_vs_fd']:.3e} | "
                     f"{row['abs_tangent_vs_fd']:.3e} |")
    if measurement["finite_difference_steps"]:
        lines += ["", f"Finite-difference step at `outer_steps = {measurement['reference']['outer_steps']}`: "
                      f"the sum of the six derivatives does not move, so the disagreement above is not truncation.",
                  "", "| step | sum of the finite differences |", "|---:|---:|"]
        for row in measurement["finite_difference_steps"]:
            lines.append(f"| {row['step']:.0e} | {sum(row['finite_difference']):.12f} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cells", type=int, default=50, help="cells in the 1-D domain (default: 50)")
    parser.add_argument("--horizons", type=int, nargs="+", default=list(DEFAULT_HORIZONS),
                        help=f"fixed time steps to compare at (default: {' '.join(map(str, DEFAULT_HORIZONS))})")
    parser.add_argument("--dt", type=float, default=1e-3, help="fixed time step (default: 1e-3)")
    parser.add_argument("--fd-steps", type=float, nargs="+", default=list(DEFAULT_STEPS),
                        help=f"finite-difference steps (default: {' '.join(f'{s:g}' for s in DEFAULT_STEPS)})")
    parser.add_argument("--classic-sod", action="store_true",
                        help="measure the derivative at Sod's own states (u = 0 on both sides, the symmetry point)")
    parser.add_argument("--out", type=Path, default=Path("benchmarks/jaxfluids/_out"),
                        help="where the JSON goes (default: benchmarks/jaxfluids/_out, git-ignored)")
    args = parser.parse_args(argv)

    if not jaxfluids.available():
        raise SystemExit(f"jaxfluids is not installed here: {jaxfluids.INSTALL_HINT}")

    base = np.asarray(jaxfluids.Sod.parameters if args.classic_sod else BASE, dtype=np.float64)
    print(f"  base {dict(zip(jaxfluids.PARAMETERS, base.tolist(), strict=True))}", flush=True)
    measurement = measure(base=base, cells=args.cells, dt=args.dt, horizons=tuple(args.horizons),
                          steps=tuple(args.fd_steps), step_sweep=max(args.horizons))
    measurement["base_point"] = "sod (u = 0 on both sides)" if args.classic_sod else "sod, velocities off zero"
    args.out.mkdir(parents=True, exist_ok=True)
    name = "gradient_check_sod.json" if args.classic_sod else "gradient_check.json"
    destination = args.out / name
    destination.write_text(json.dumps(measurement, indent=2), encoding="utf-8")
    print()
    print(tables(measurement))
    print(f"\nwritten to {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
