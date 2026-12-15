# 07 — OpenFOAM, FEniCSx and CalculiX end to end

One contract, six methods, eleven backends. `pinneapple_simulation.external_solvers` puts a solver behind
`check_environment` / `prepare` / `run` / `wait` / `results` / `cancel`, so a neutral `SolverCase` goes into
any of the eleven registered backends — OpenFOAM, CalculiX, FEniCSx, SU2, Elmer, MOOSE and MBDyn, three
commercial solvers, and the in-process hexahedral FEM — and the fields come back in one schema with
provenance naming the backend and its version. Use it when a case has to run in a real solver and the result
has to be *read*, not assumed. A backend that is not installed is reported
**blocked with the probe's own words** — never as a run that produced numbers.

## Template

```python
import glob
import os

from pinneapple_simulation.external_solvers import get_solver

# OpenFOAM on this machine is the Homebrew cask: its environment is a bashrc inside the app, not something on PATH
bashrc = os.environ.get("FOAM_BASHRC") or next(
    iter(glob.glob("/Applications/OpenFOAM-*.app/Contents/Resources/etc/bashrc")), None)

for name, options in (("openfoam", {"bashrc": bashrc}), ("calculix", {}), ("fenicsx", {})):
    report = get_solver(name, **options).check_environment()
    print(f"{name:<9} {report.ok!s:<5} {report.version or '-':<7} {report.why()[:60]}".rstrip())
```

**What to expect** on this machine:

```
openfoam  True  v2606
calculix  True  2.23
fenicsx   True  0.10.0
```

A backend that is not there prints `False` and the reason — `blockMesh and icoFoam: OpenFOAM not found (blockMesh,
icoFoam not on PATH and no bashrc)`, or `dolfinx ...` for a Python environment without it. The probe is the
diagnosis: it sources the bashrc, imports in the interpreter the FEniCSx leg would use, and looks for `ccx` on
`PATH`, then `PINNEAPPLE_CCX`, then the local prefixes — a solver installed but not exported is not missing.

The same case through two backends, in one schema:

```python
import tempfile
from pathlib import Path

from pinneapple_simulation.external_solvers import get_solver
from pinneapple_simulation.external_solvers.contract import SolverCase

tips = {}
with tempfile.TemporaryDirectory() as workdir:
    for name in ("calculix", "solid-fem"):
        solver = get_solver(name, workdir=Path(workdir) / name)
        solver.prepare(SolverCase.cantilever())
        solver.run()
        status = solver.wait(timeout=300.0)
        results = solver.results()
        tips[name] = results.scalars["max_displacement"]
        print(name, status.state, results.version, results.backend, sorted(results.units))

print({name: round(tip, 9) for name, tip in tips.items()}, round(abs(tips["calculix"] / tips["solid-fem"] - 1), 6))
```

**What to expect.**

```
calculix converged 2.23 calculix ['S', 'U', 'max_displacement']
solid-fem converged 1.0.2 pinneapple-solid-fem ['S', 'U', 'max_displacement']
{'calculix': 0.000190748, 'solid-fem': 0.000189928} 0.004321
```

The same clamped 1 × 0.1 × 0.1 m steel cantilever under a 1 kN tip load, solved by `ccx` (C3D20R) and by the
in-process hexahedral FEM: the two tip deflections agree to 0.4 %, and each is within 2 % of Timoshenko beam
theory — that check is `tests/test_solver_contract.py::test_real_ccx_and_the_in_process_fem_agree_on_the_cantilever`.
`results()` is the same shape for both: a nodal `U` array, an `S` array, the scalars and a units map, with
`results.backend` naming which solver produced them.

The two backends the cantilever does not touch, through the same three calls. OpenFOAM is not on `PATH` by
default — on this machine it is the Homebrew cask, and its environment is the `etc/bashrc` inside the app — and
the FEniCSx leg needs `dolfinx` in an interpreter the backend can reach. Both are probed first, and a backend that
is not there prints its blocked reason instead of raising:

```python
import glob
import os
import tempfile
from pathlib import Path

from pinneapple_core.workflows.templates import CASES_DIR
from pinneapple_simulation.external_solvers import get_solver
from pinneapple_simulation.external_solvers.contract import SolverCase

bashrc = os.environ.get("FOAM_BASHRC") or next(
    iter(glob.glob("/Applications/OpenFOAM-*.app/Contents/Resources/etc/bashrc")), None)

with tempfile.TemporaryDirectory() as workdir:
    flow = get_solver("openfoam", workdir=Path(workdir) / "foam", bashrc=bashrc)
    report = flow.check_environment()
    if report.ok:
        flow.prepare(SolverCase.case_directory(CASES_DIR / "cavity", solver="icoFoam",
                                               edits=[{"file": "system/controlDict", "key": "endTime", "value": "0.1"}]))
        flow.run()
        flow.wait(timeout=600.0)
        print("openfoam", report.version, {k: v.shape for k, v in flow.results().fields.items()})
    else:
        print("openfoam blocked:", report.why())

    heat = get_solver("fenicsx", workdir=Path(workdir) / "fenics")
    report = heat.check_environment()
    if report.ok:
        heat.prepare(SolverCase.conduction())
        heat.run()
        heat.wait(timeout=600.0)
        print("fenicsx", report.version, heat.results().scalars)
    else:
        print("fenicsx blocked:", report.why())
```

**What to expect.** Two lines on a machine that has both:

```
openfoam v2606 {'p': (400,), 'U': (400, 3)}
fenicsx 0.10.0 {'dofs': 289}
```

The cavity runs ten `icoFoam` steps and its `p`/`U` come back sampled on the 400-cell mesh, the field shapes read
from the case's own time directory. The FEniCSx conduction case reports 289 dofs from the bridge's rectangle —
that leg needs `dolfinx` in *some* interpreter, which the backend finds and imports in (`fenics/remote.py`), and
`openfoam blocked: ...`/`fenicsx blocked: ...` with the probe's reason is the other possible answer. The record of
all three runs, with versions and field shapes, is `docs/program/backend_runs.json`, written by
`scripts/program/backend_runs.py`.

## Where it lives

- `pinneapple_simulation/external_solvers/contract.py` — `SolverCase`, `ExternalSolver`, `Requirement`,
  `EnvironmentReport`, `SolverStatus`, `SolverResults`, `classify_run`.
- `pinneapple_simulation/external_solvers/backends.py` — the backend classes and `get_solver`.
- `pinneapple_simulation/external_solvers/openfoam/environment.py` — `find_bashrc`, `probe`.
- `pinneapple_simulation/external_solvers/calculix/runner.py` — `ccx_executable` (`PINNEAPPLE_CCX`, `PATH`, local
  prefixes).
- `pinneapple_simulation/external_solvers/fenics/remote.py` — runs the same `FEnicsBridge` in the interpreter that
  has `dolfinx`, JSON in and `.npz` out.
- `scripts/program/backend_runs.py` + `docs/program/backend_runs.json` — the three runs, recorded.
- Tests: `tests/test_solver_contract.py`, `tests/test_program_backend_runs.py`.
