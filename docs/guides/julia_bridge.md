# The Julia bridge: SciML from PINNeAPPle

Julia's scientific ecosystem has solvers Python does not: DifferentialEquations.jl's stiff, DAE, SDE and delay
solvers with sensitivities, and ModelingToolkit's acausal component models. This page is the one way to use them from
PINNeAPPle: one process-wide session, one pinned environment, and one integration call (issue #506). The CFD
solvers of #484 and the SUNDIALS back-end of #501 plug into the same session and the same `integrate`.

Nothing is copied from those projects: they are MIT-licensed Julia packages installed into their own environment and
called through `juliacall` (also MIT), as a separate runtime -- PINNeAPPle ships no Julia code of theirs and no
compiled artefact.

## Install

```bash
pip install "pinneapple[julia]"     # juliacall; it downloads Julia itself on first use, into the Python environment
```

Then, once:

```python
from pinneapple_simulation.julia import julia_available, session

julia_available()                      # False if juliacall is not installed -- and it starts nothing to answer
jl = session("DifferentialEquations")  # starts Julia, installs the pinned environment on first use
print(jl.version, jl.resolved_versions()["DifferentialEquations"])
```

`julia_available()` and the import of the package are lazy: importing `pinneapple_simulation.julia` imports no Julia
and downloads nothing.

## The environment

`pinneapple_simulation/julia/Project.toml` is shipped in the wheel and is the pin: DifferentialEquations.jl,
ModelingToolkit.jl and ForwardDiff.jl, each at a `~` version requirement, on Julia 1.10 or newer. On first use it is
copied to a cache directory and `Pkg.instantiate()` installs exactly what it names, printing what it is installing.
The resolved `Manifest.toml` is written **in that cache directory** and stays there: a manifest resolved on one Julia
version and platform cannot be instantiated on another, so what travels with PINNeAPPle is the `Project.toml`, and
the manifest is the record of what a machine actually installed (`julia_manifest_path()` names it; the versions are
`JuliaSession.resolved_versions()`).

| Variable | Effect |
|---|---|
| `PINNEAPPLE_JULIA_ENV` | the environment directory to use instead of the cache one -- point CI at it and cache it |
| `JULIA_DEPOT_PATH` | where Julia keeps its package downloads and compiled cache (juliacall's own setting) |
| `XDG_CACHE_HOME` | the cache root; the environment goes in `$XDG_CACHE_HOME/pinneapple/julia-env-<pin hash>` |

The directory is keyed by the hash of the `Project.toml`, so editing the pin gives a fresh environment instead of
silently reusing the old one, and two checkouts with different pins do not fight over one environment.

When Julia cannot be used at all, the error is `JuliaNotAvailable` (an `ImportError`, like the other missing-extra
errors of this library) and its message names the install:

```text
the Julia bridge needs the juliacall package, which is not installed (No module named 'juliacall').
  Fix: pip install "pinneapple[julia]"  (installs juliacall) -- juliacall downloads Julia itself on first use; set
       JULIA_DEPOT_PATH to choose where its packages live
```

`juliacall` warns once that `torch` was imported before it. The warning comes from `juliacall` and is left visible;
the solves on this page ran with it.

## Integrating an ODE on a Julia solver

`integrate` is the same call the SciPy back-end serves; only `backend=` changes, so a comparison is a loop:

```python
import numpy as np
from pinneapple_simulation.numerical_solvers.ode_integrate import backends, integrate

robertson = lambda t, y: np.array([-0.04 * y[0] + 1e4 * y[1] * y[2],
                                   0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] ** 2,
                                   3e7 * y[1] ** 2])
print(backends())                  # {'julia': ..., 'scipy': ...}

scipy_run = integrate(robertson, [1.0, 0.0, 0.0], (0.0, 1e5), backend="scipy", method="stiff")
julia_run = integrate(robertson, [1.0, 0.0, 0.0], (0.0, 1e5), backend="julia", alg="Rodas5P")
print(julia_run["retcode"], julia_run["n_steps"], julia_run["nf"])
print(np.max(np.abs(julia_run["y"][:, -1] - scipy_run["y"][:, -1])))
```

`method=` is backend-neutral (`"auto"`, `"stiff"`, `"bdf"`, `"nonstiff"`, `"explicit"`), and each back-end maps it to
its own algorithm: `"stiff"` is Radau on SciPy and `Rodas5P` on Julia, `"bdf"` is BDF and `FBDF`, `"nonstiff"` is
RK45 and `Tsit5`. `alg=` names the back-end's own algorithm and wins over `method=` -- `"Rodas5P"`, `"Rodas4"`,
`"Rosenbrock23"`, `"KenCarp4"`, `"QBDF"`, `"FBDF"`, `"Tsit5"`, `"Vern7"`, and any Julia expression
DifferentialEquations understands, such as `"AutoTsit5(Rosenbrock23())"`.

The result is the mapping `solve_stiff_reaction_network` returns -- `"t"` (m,), `"y"` (n, m), `"success"` -- plus
what a comparison needs: `backend`, `alg`, `retcode`, `nf` (right-hand-side evaluations), `n_steps`, `n_rejected`,
`runtime_s` (the solve as the solver timed it) and `message`. **A failed solve does not raise**: `success` is False
and `message` says why, so a benchmark can record the failure instead of dying on it. Check it.

`clip_negative=` clips the state at zero before every evaluation, the convention
`solve_stiff_reaction_network` defaults to for concentrations; here it is off, because it changes the right-hand side
for any state that is legitimately negative.

### What the bridge costs, and how to avoid paying it

With a Python callable the right-hand side crosses the bridge at every step (Julia calls Python, Python returns an
array). That is the honest price of driving a Julia solver from a Python model, and the benchmark below measures it
in the `julia` row. When the model is already Julia source, hand it over as source instead and pay nothing per step:

```python
from pinneapple_simulation.julia import integrate_expression

run = integrate_expression("(u, p, t) -> [-p[1]*u[1], p[1]*u[1] - p[2]*u[2]]",
                           [1.0, 0.0], (0.0, 2.0), "Rodas5P", t_eval=np.array([2.0]), params=[1.5, 0.4])
```

The same choice is available on `integrate` itself, as `rhs="(u, p, t) -> [...]"` with `backend="julia"`.

## Sensitivities: what is and is not supported

| Asked for | Result |
|---|---|
| `rhs=` (Julia source), `params=[...]`, `sensitivity="forward"` | `"s"`: d(state)/d(parameter) at every output time, shape `(n_states, n_params, n_times)`, by forward-mode AD through the whole solve (`ForwardDiff.jacobian` around `solve`), the differentiable-programming route DifferentialEquations documents |
| `f=` (Python callable), `sensitivity="forward"` | raises: the dual numbers cannot cross into a Python function that knows nothing about them. Use `rhs=` |
| `sensitivity="adjoint"` | not implemented: SciMLSensitivity's adjoint methods give the gradient of a *scalar* cost, not the state Jacobian this call returns |
| `backend="scipy"`, any `sensitivity=` | raises, with the backend to switch to |

```python
run = integrate(None, [1.0, 0.0], (0.0, 2.0), backend="julia",
                rhs="(u, p, t) -> [-p[1]*u[1], p[1]*u[1] - p[2]*u[2]]",
                params=[1.5, 0.4], t_eval=np.array([2.0]), sensitivity="forward")
run["s"][0, 0, 0]        # du1/dp1 at t = 2: -t exp(-p1 t) = -0.0996
```

`tests/test_julia_bridge.py` checks that number against the analytic derivative and against a finite difference.

## A thermal-fluid circuit in ModelingToolkit

`ModelingToolkit.jl` is the acausal half of SciML: components declare ports, `connect` ties ports together, and the
tool turns the network into the ODE system -- the Julia counterpart of the Modelica path
([external solvers](external_solver_contract.md), the FMI/ModelOpenica bridge). The circuit here is a lumped heat
exchanger: a heater pushes `Q` into a wall node, the wall exchanges heat with a fluid node through `R_wall` and leaks
to ambient through `R_leak`, and the fluid leaves at its own temperature carrying `mdot_cp (T_fluid - T_amb)` away.

```python
from pinneapple_simulation.julia.modelingtoolkit import CircuitParams, simulate_circuit, steady_state, sweep_circuit

params = CircuitParams(Q=1000.0)
run = simulate_circuit(params, t_end=1800.0)
print(run["T_wall"][-1], run["T_fluid"][-1], run["steady_state"], run["steady_state_error"])

table = sweep_circuit([CircuitParams(Q=q) for q in (500.0, 1000.0, 2000.0)], t_end=4000.0)
print(table.keys())        # param_*, sim_*, exact_*, error_*, success
```

The check on every row is the energy balance in closed form, not the solver compared with itself: at steady state
`Q_f = Q / (1 + (1/mdot_cp + R_wall)/R_leak)`, `T_fluid = T_amb + Q_f/mdot_cp`, `T_wall = T_fluid + Q_f R_wall`.
`simulate_circuit` reports `steady_state_error` as the relative difference, and `sweep_circuit` carries it as a
column of the dataset.

`compare_with_modelica(params)` runs the same two-node balance, written in Modelica
(`pinneapple_simulation.julia.modelingtoolkit.MODELICA_MODEL`), through OpenModelica with the existing
`simulate_mo` bridge and reports the maximum relative difference between the two trajectories. Where OpenModelica is
not installed it returns `{"ran": False, "reason": ...}` -- it never reports agreement it did not measure.

## Benchmarks: SciPy against Julia on the Hairer-Wanner problems

`pinneapple_simulation.numerical_solvers.hairer_wanner` holds Robertson, HIRES and POLLU as one table of
`coefficient * product(y_i ...)` terms (Hairer & Wanner 1996), generates **both** right-hand sides from that table,
and solves each problem at a series of tolerances with every back-end:

```python
from pinneapple_simulation.numerical_solvers.hairer_wanner import benchmark

result = benchmark()             # scipy, julia (Python right-hand side), julia (Julia source)
print(result.markdown())         # the table, and a note for anything that was not measured here
```

The error is the relative L2 norm of the whole trajectory, ``||y - ref|| / ||ref||``, against a reference computed
in the same run at `rtol=1e-13` (SciPy's Radau, cross-checked against Julia's `Rodas5P`; `result.reference_agreement`
reports their difference) -- never a quoted number. The norm is taken over all states and times rather than per
state: Robertson's `y2` falls to 1e-5 and `y3` to 5e-6, so a per-state relative error is dominated by the components
that carry almost nothing -- it reads about three orders of magnitude larger than the error the solver made and moves
with their rounding instead of with the tolerance. The stricter per-state figure is kept beside it in every row as
`error_per_state`, for the record. The two Julia rows answer different questions: `julia` calls the same Python
right-hand side SciPy calls, so the difference from the SciPy row is what the bridge costs per step; `julia (Julia
source)` hands the right-hand side over as source, which is the solver without the crossing.

MACHINE_MEASURED_TABLE

## What is not here

- No adjoint sensitivities, no SDE/delay sensitivities, and no sensitivities through a Python right-hand side (above).
- No dae `integrator` object exposed: `integrate` is a one-shot call. `rhs=` with a `DifferentialEquations` DAE is
  reachable from Julia source, but the Python side only sees the trajectory.
- The pinned environment installs DifferentialEquations and ModelingToolkit together on first use (a few minutes the
  first time); `PINNEAPPLE_JULIA_ENV` plus a cached directory is the way to avoid repeating it in CI.
- The session is one process-wide Julia runtime: two threads calling into it are serialised on the session's lock.
