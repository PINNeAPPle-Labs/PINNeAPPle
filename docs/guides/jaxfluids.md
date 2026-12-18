# JAX-Fluids: a compressible case from the numbers, and the gradient through it

`pinneapple_simulation.external_solvers.jaxfluids` puts
[JAX-Fluids](https://github.com/tumaer/JAXFLUIDS) — Bezgin, Buhendwa & Adams, *JAX-FLUIDS: a fully-differentiable
high-order computational fluid dynamics solver for compressible two-phase flows*, Computer Physics Communications 282
(2023), 108527 — behind this library's way of doing things. The compressible cases in PINNeAPPle write a
configuration file and read a log; this one is a JAX program, so two things become possible that are not possible with
OpenFOAM or SU2: the whole integration is differentiable, and the initial condition can be an input to a gradient.

The bridge is deliberately narrow. It **writes** a 1-D single-phase compressible case out of the numbers you give it,
**runs** it, **reads** the newest frame back into the neutral schema every external solver in the library answers in,
and **differentiates** a scalar functional of the trajectory with respect to the two states of the Riemann problem.
Nothing else — two-phase flow is not bridged here, and the last section says so plainly.

Everything on this page was measured on 2026-12-11 with `jaxfluids` **0.2.1** (git master `b9774a1`), `jax` **0.10.2**,
CPU, double precision. The tables and the commands that regenerate them are in
[`benchmarks/jaxfluids/RESULTS.md`](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/main/benchmarks/jaxfluids/RESULTS.md).

## Install

**JAX-Fluids is not on PyPI.** `pip install jaxfluids` resolves nothing: there is no wheel, and a pinned version is
not available from an index. Install the tested commit separately in an authorised research environment. PyPI does not accept direct URL dependencies in package metadata:

```bash
pip install "git+https://github.com/tumaer/JAXFLUIDS.git@b9774a1"
# Or, from a source checkout: pip install -r constraints/jaxfluids-research.txt
```

It is optional and imported at call time, so the base library works on a machine that has never heard of it:

```python
from pinneapple_simulation.external_solvers import jaxfluids

jaxfluids.available()      # False, and no exception, when it is not installed
jaxfluids.version()        # None, or "0.2.1"; never raises
```

Calling anything that needs the package without it raises `ImportError` carrying the git URL — not a PyPI name that
would send you nowhere.

## The GPL-3.0 boundary, and why calling it is safe

JAX-Fluids is **GPL-3.0**. PINNeAPPle is Apache-2.0 and must stay that way, so the line is drawn at the process and
the distribution, not at the import:

* **nothing from JAX-Fluids is copied, ported, paraphrased or vendored here.** The module imports the installed
  package, hands it two dictionaries of numbers, and reads back an HDF5 file;
* the GPL-3.0 code stays in its own distribution, is never redistributed with this library, and is not linked into
  it — a user who wants it installs it themselves, which is what makes the dependence an opt-in;
* the reference the Sod measurement is judged against is **this repository's own** exact Riemann solution
  (`pinneapple_physics.pde_environment.presets.astrophysics.sod_exact_solution`, Toro's construction), not
  JAX-Fluids' — so the acceptance test does not need the GPL package at all, and passes on a machine where it is not
  installed;
* the case schema was read off the upstream `sod.json` and then written from our own values; no upstream file is
  shipped, and the two upstream files that are stale (they use the singular key `boundary_condition` and the current
  code rejects them) are not used.

If you are distributing a product, the install command is the place the licence question is settled: `pinneapple`
alone does not install this GPL solver. The `pinneapple[jaxfluids]` extra is now an empty compatibility marker; use the pinned research install above. Commercial artifacts must not install or bundle JAX-Fluids.

## Write the case

The two states of a 1-D Riemann problem, the domain and the gas are the whole input:

```python
from pinneapple_simulation.external_solvers import jaxfluids

problem = jaxfluids.RiemannProblem(left=(1.0, 0.0, 1.0),        # density, velocity, pressure
                                   right=(0.125, 0.0, 0.1),
                                   interface=0.5, gamma=1.4, end_time=0.2)
case = jaxfluids.case_setup(problem, cells=200, x_range=(0.0, 1.0))
numerical = jaxfluids.numerical_setup(cfl=0.5)        # RK3, WENO5-Z, HLLC, Einfeldt speeds, double precision
```

`case` and `numerical` are the two dictionaries `InputManager` takes — case first, as its constructor demands. They
can be inspected before anything runs, and `write_case(directory)` puts them on disk as the two JSON files if a person
would rather read them than a dict. The defaults are the classic Sod data and the scheme the measurements below were
taken with.

The values are validated where they can be: a domain that does not increase, an interface outside it, a
non-positive density or pressure, `gamma <= 1`, a CFL outside `(0, 1]` — each raises with the number that was wrong
rather than producing a case the solver refuses three minutes later.

## Run it, read it back

```python
run = jaxfluids.run_case("benchmarks/jaxfluids/_out/sod", cells=200)

run.solutions          # every data_<t>.h5 the run wrote, ordered by the time in the name
run.newest             # the last frame: the state at (or just past) end_time
run.frame_times        # the time of each frame, read off the name
frame = jaxfluids.read_solution(run.newest)
frame["x"], frame["density"], frame["velocity"], frame["pressure"], frame["time"]
```

The run writes `<directory>/<case_name>/domain/data_<t>.h5` and an `output.log` beside it, and `run_case` clears
`<directory>/<case_name>` first so the frames of one run are never mixed with the previous one's.

One detail of the installed version is worth knowing, because it is easy to get wrong: in the HDF5, `/domain/gridX`
holds the **cell centres** (`nx` values) and `/domain/gridFX` the **face grid** (`nx+1`). Both are returned. The
primitives are stored with the singleton axes of a 3-D array — `(1, 1, nx)` for density and pressure, `(1, 1, nx,
ncomp)` for velocity — and the reader drops them, so you get 1-D arrays and a velocity of shape `(nx, ncomp)`.

`results(path)` hands the frame over as `SolverResults`, the same type OpenFOAM, SU2 and the rest answer in, with
`density`, `pressure` and `velocity` as fields, the cell centres as coordinates, the time and the cell count as
scalars, and `to_upd()` behind it for the rest of the library. `units` is left empty on purpose: a JAX-Fluids case is
written without a unit system, so the fields are in whatever units the two states were given, and claiming SI would be
an invention.

## Judge it: the exact solution, not a table

`compare_to_exact(frame)` returns the integral `L1` error of density, velocity and pressure against the exact
Riemann solution **at the time the frame stands at**. The time is taken from the frame and not from `end_time`,
because the solver stops on a save interval: the last frame of the 200-cell Sod run is at `t = 0.2009`, and judging it
against the exact solution at `0.2` would charge the difference to the scheme.

That is the measurement in `benchmarks/jaxfluids/sod_convergence.py`, at four resolutions:

| cells | L1(rho) | order | L1(p) | order | wall (s) |
|---:|---:|---:|---:|---:|---:|
| 50 | 7.192e-03 | -- | 5.831e-03 | -- | 4.0 |
| 100 | 3.972e-03 | 0.86 | 2.937e-03 | 0.99 | 2.4 |
| 200 | 2.040e-03 | 0.96 | 1.533e-03 | 0.94 | 2.9 |
| 400 | 1.038e-03 | 0.97 | 7.295e-04 | 1.07 | 2.7 |

**The observed order is one, and that is the right answer.** The scheme is RK3 with WENO5-Z reconstruction and HLLC
fluxes — fifth order in space on a smooth solution — but Sod carries a shock, a contact and two corners, and an `L1`
norm over a domain containing a jump converges at first order however high the order of the scheme, because the error
is dominated by the cells that straddle it. A study reporting fifth order here would be measuring a different problem.

## The differentiable path

The reason to have this backend at all. The six numbers of the Riemann problem go in, a scalar comes out, and one
backward pass through the integration gives all six derivatives:

```python
import jax.numpy as jnp
from pinneapple_simulation.external_solvers import jaxfluids

def functional(primitives, times):
    """Any scalar you can write in JAX, of the trajectory in [density, u, v, w, pressure]."""
    return jnp.mean(primitives[-1][0] ** 2)          # mean squared density of the final frame

result = jaxfluids.forward_and_grad(functional, cells=50, dt=1e-3, outer_steps=200)
result.value          # the functional of the run
result.gradient       # d value / d (rho_L, rho_R, u_L, u_R, p_L, p_R), in that order
result.parameters     # the six numbers it was taken at
result.trajectory     # every frame, (steps + 1, 5, nx)
```

`times` is the fixed-step time vector, and the trajectory is the same one `feed_forward(...)` returns — the wrapper
around `SimulationManager._feed_forward`, which is a **private** method of the installed version (the entry point its
own tutorial uses, and the only one that returns the trajectory instead of writing frames). Because it is private,
`tests/test_jaxfluids_bridge.py` pins what the wrapper assumes about it: the first frame is the initial condition, the
trajectory has one frame more than there are steps, and the times are `t0 + n·dt` and not the CFL-adapted ones a
conventional run uses.

### What the gradient is worth, measured

The gradient is checked against a central finite difference of the same functional, with the same solver and the same
fixed step. The functional is smooth on purpose (`mean(rho^2 + u^2 + p^2)` on the final frame): a finite difference of
a functional containing a captured shock would also be differencing the position of the discontinuity.

| steps | frame t | max abs(reverse mode − finite difference) | abs(tangent − finite difference) |
|---:|---:|---:|---:|
| 1 | 0.0010 | 1.851e-08 | 8.771e-10 |
| 5 | 0.0050 | 1.705e-10 | 2.241e-11 |
| 20 | 0.0200 | 1.665e-07 | 3.907e-10 |
| 100 | 0.1000 | 5.654e-04 | 9.595e-10 |
| 200 | 0.2000 | 2.884e-03 | 1.952e-08 |

Read that table as a warning, not a tolerance. The reverse-mode gradient agrees with the finite difference to `2e-8`
after one step and drifts to `2.9e-3` — 0.3 % on `velocity_left` — after 200. The drift is not truncation in the
finite difference: shrinking its step from `1e-4` to `1e-6` moves the answer onto the tangent's value and never onto
the reverse-mode one. It is the **adjoint** that drifts, and `forward_and_tangent` — `jax.jvp` through the same graph
— stays at `2e-8` over the same 200 steps. A scheme with WENO weights, limiters, positivity guards and Riemann-solver
switches is smooth only piecewise, and the backward pass accumulates those kinks while the forward pass does not.

So: `forward_and_grad` is the right tool for a parameter fit that can live with `1e-3` on a long horizon, and it costs
one backward pass (3.7 s for the 200-step Sod case once the trace is warm) instead of twelve forward runs.
`forward_and_tangent` gives one direction exactly, at one forward run per direction — the tool for a check, or for a
gradient-free step with a trustworthy slope. At Sod's own states the drift is larger, `9.6e-3` on `velocity_left`,
because `u = 0` on both sides is the symmetry point of the case, where `|u|` and the maximum of the signal speeds have
no derivative and a central difference returns the average of two one-sided derivatives; the benchmark moves the
velocities off zero for the main table and measures that point separately.

## Run the measurements

```bash
~/pp-jaxfluids/bin/python -m benchmarks.jaxfluids.sod_convergence        # 16 s, four resolutions
~/pp-jaxfluids/bin/python -m benchmarks.jaxfluids.gradient_check          # 2 min 10 s, three derivatives
~/pp-jaxfluids/bin/python -m benchmarks.jaxfluids.gradient_check --classic-sod
```

Each writes a JSON under `benchmarks/jaxfluids/_out/` (git-ignored) and prints the table above. The scripts use
whichever interpreter runs them, so point that at one that has `jaxfluids` installed.

## What this does not cover

* **Two-phase flow.** JAX-Fluids has a level-set model and a diffuse-interface model over its five-equation schemes;
  **neither is bridged here.** The case writer emits one ideal-gas equation of state and one material, and nothing in
  the bridge has been run on a second fluid.
* **Viscous flow, 3-D geometry, the machine-learning callbacks.** The bridge writes a 1-D inviscid case. The
  dictionaries it produces would have to grow to reach the rest, and none of it has been measured.
* **Registration in the solver contract.** `pinneapple_simulation.external_solvers.contract` and its `backends` module
  do not know about this solver yet: there is no `ExternalSolver` subclass, so `get_solver("jaxfluids")` raises and
  the neutral `SolverCase` cannot be handed to it. That is a follow-up rather than an omission — those two files are
  owned by another change in flight — and it is what would give this bridge the `check_environment` / `prepare` /
  `run` / `status` / `results` interface the other eight backends share.
* **A validity claim.** `pinneapple_catalog` has no entry that would let this bridge, or JAX-Fluids through it, be
  called *validated*. What is measured is one case against one exact solution and one gradient against one finite
  difference; that is evidence about the bridge, not a certification of the solver.
