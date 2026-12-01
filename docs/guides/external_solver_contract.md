# External solvers: one interface, six backends, and what is out of scope

OpenFOAM, CalculiX, ANSYS Fluent, FEniCSx and MATLAB arrived in this library one at a time, each with its own case
layout, its own health check, its own log parsing and its own idea of what "finished" means. Adding the fourth solver
meant reading the third one's code, which is the problem
[`pinneapple_simulation.external_solvers.contract`](../api/pinneapple_simulation/index.md) removes: the gap was never
coverage, it was the contract.

## The contract

| Method | Answers |
|---|---|
| `check_environment()` | what this machine is missing -- executable, version, licence, environment, Python module -- with the evidence and the fix. **Never raises.** |
| `prepare(case)` | materialises a neutral `SolverCase` (physics, geometry, material, mesh, boundary conditions, loads) into that backend's own input |
| `run()` | starts it in its own session and returns a `RunHandle` |
| `status()` | `queued` / `running` / `converged` / `diverged` / `failed` / `cancelled`, with the log lines that say so |
| `results()` | fields and scalars in one schema (`to_upd()` hands them to the rest of the library), provenance naming the backend and its version |
| `cancel()` | idempotent -- a second call reports the same state |

Two rules make it useful:

* **the environment verdict never raises.** A solver that is not installed is a paragraph with a fix, not an exception
  in the middle of a campaign:
  `raise_if_missing()` is the only thing that raises, and it raises the same text.
* **there is one definition of "finished"** (`classify_run`): a divergence marker in the log outranks the exit code,
  which outranks the artefact the solver had to write, which outranks the solver's own end marker. A run that blew up
  numerically is never reported as a mere failure -- the two are different answers because the reader does different
  things with them.

```python
from pinneapple_simulation.external_solvers import SolverCase, check_all, get_solver

for name, report in check_all().items():
    print(report.explain())                  # what each solver needs, what this machine lacks, the fix per line

solver = get_solver("calculix", workdir="run")
solver.check_environment().raise_if_missing()
solver.prepare(SolverCase.cantilever(P=1000.0))
solver.run()
print(solver.wait().explain())               # converged / diverged / failed, with the evidence
sample = solver.results().to_upd()           # the neutral scientific schema, provenance included
```

## The six backends

| key | wraps | needs |
|---|---|---|
| `openfoam` | `openfoam.campaign`, `openfoam.field_reader` | an OpenFOAM environment: the probe sources the `bashrc` (the step's, `FOAM_BASHRC`, or one found under `/usr/share/openfoam`, `/opt/openfoam*`, `/Volumes/OpenFOAM*`) and asks it for the executables and the version, because a distribution package puts `blockMesh` on `PATH` but the binaries only run with the environment loaded |
| `calculix` | `calculix.inp`, `calculix.frd`, `calculix.runner` | `ccx` on `PATH` or Docker for the bundled image (no licence -- CalculiX is GPL); a `.frd` holding non-finite displacements is reported `diverged` even when the exit code is 0 |
| `fenicsx` | `numerical_solvers.fenics_bridge` | DOLFINx 0.8 to 0.11 (see below) or legacy FEniCS; plane elasticity and steady conduction |
| `ansys-fluent` | `ansys.runner`, `ansys.journal_builder` | the `fluent` launcher **and a licence** (`ANSYSLMD_LICENSE_FILE` or `LM_LICENSE_FILE`) -- the licence is part of the environment verdict, not a surprise at start |
| `matlab` | `matlab.runner`, `matlab.mat_io` | `matlab` on `PATH`; the licence is checked by the launcher, so that requirement is reported as unverified rather than as a pass |
| `solid-fem` | `numerical_solvers.solid_fem` | nothing: it solves in this process (8-node hexahedra with incompatible modes, the element Abaqus calls C3D8I) |

The same neutral case goes through more than one backend: a 1 x 0.1 x 0.1 m steel cantilever under a 1 kN tip load
returns **0.9937** of the Timoshenko tip deflection through CalculiX (C3D20R) and **0.9894** through the in-process
FEM (C3D8I equivalent) -- same schema, provenance naming each backend and its version, 0.6 % apart.

## FEniCSx: the version is part of the environment

`numerical_solvers.fenics_bridge` calls `functionspace(mesh, element)` and `dolfinx.fem.petsc.LinearProblem`. The
backend therefore reports the release as a *requirement*, and the range is the one the bridge was **measured** on:

```
[missing] dolfinx version: 0.12.0 is outside what this bridge speaks (0.8-0.11: the bridge sends
          petsc_options_prefix only where the signature has it, and was tested up to 0.11) (fix: conda install ...)
```

Installed and usable are different answers, and the report says which one this machine has. On 01/12/2026 the
earlier claim here -- that 0.10 "removed `LinearProblem`" -- was measured and was simply wrong: the class is still
there, and what 0.10 made required is a keyword, `petsc_options_prefix`. The bridge now reads that keyword off the
constructor's signature, so 0.8 through 0.11 run from one code path and the version a machine happens to have stops
being a wall.

The same round found a second thing the pin had been hiding. PETSc's default `ksp_rtol` is 1e-5, coarser than the
mesh: a *linear* temperature profile, which P1 elements reproduce exactly, came back with a 2e-6 relative error that
**did not fall with refinement** -- a mesh study would have read the solver's tolerance as discretisation. With the
tolerance set to 1e-10, measured against `conduction_profile` on DOLFINx 0.10.0 (`L = 1`, `H = 1`, `k = 2`,
`T = 300 -> 400`, `nx` from 16 to 64):

| case | cells | max error at the degrees of freedom |
|---|---|---|
| `source = 0` (exact solution is linear, in the space) | 16 / 32 | 4.4e-08 K / 7.9e-08 K (0.0 % of the 100 K range) |
| `source = 100` (exact solution is quadratic, outside the space) | 16 / 32 / 64 | 4.4e-08 / 7.2e-08 / 6.6e-07 K |

Both are rounding rather than discretisation, and that is a property of this configuration, not a general one: the
source does not depend on `y`, so each row of the mesh is a 1-D problem, and the P1 Galerkin solution of `-u'' = f`
is nodally exact in 1-D. Inside the elements the sourced case is second-order, where the degrees of freedom cannot
see it. Each solve took under 0.2 s.

### The environment, because two OpenMP runtimes in one process is a wall

DOLFINx is only on conda-forge; `torch` from PyPI ships its own `libomp.dylib`. Put the two in one environment and
the process dies before any of this code runs:

```
OMP: Error #15: Initializing libomp.dylib, but found libomp.dylib already initialized.
```

Measured on 01/12/2026: `import torch` alone fails in a conda environment whose `lib/` already holds `llvm-openmp`,
and `pinneapple_simulation` imports torch on the way to the bridge (`numerical_solvers/base.py`). The recipe that
works is to take `pytorch` from conda-forge too, so both link the same runtime:

```
mamba create -n pp-fenicsx -c conda-forge python=3.12 fenics-dolfinx pytorch
```

`conda install -c conda-forge pytorch` into an environment that already has a pip `torch` leaves a mixed
`site-packages/torch` behind and can fail mid-link; create the environment with both, or uninstall the pip one first.
Installing conda-forge `pytorch` also upgrades the PETSc stack, which moved DOLFINx 0.9 to 0.10 here -- worth
knowing before pinning anything, and harmless now that the bridge spans 0.8 to 0.11.

## Code_Aster and MBDyn: what is missing is a package, not a backend design

Neither has a backend here, and the reason is the same for both. Measured on 01/12/2026:

| solver | on macOS | on Ubuntu 24.04 |
|---|---|---|
| Code_Aster | no formula or cask in Homebrew, no package on conda-forge | **not packaged**: `apt-cache search` finds no `code-aster` with `main universe restricted multiverse` all enabled |
| MBDyn | no formula or cask | **not packaged**: no `mbdyn` in the same repositories |

So the two are a **source build**, not an install: Code_Aster alone brings its own Python and a two-gigabyte
toolchain, and MBDyn is small but needs BLAS/LAPACK and its own MBDyn math library. Writing a backend before a
solver exists to run it is the failure the COMSOL paragraph below describes -- `check_environment()` would report a
missing executable forever, and every test would skip. The order that works is: get the binary, then the backend,
then the benchmark. A Linux VM (`limactl` with `--vm-type=vz`) is now the cheapest place to do the first step; it is
what put OPM Flow on this machine.

### MBDyn: the first step is done, and it is measured

Built from source in that VM on 01/12/2026 -- the upstream tree is `https://public.gitlab.polimi.it/DAER/mbdyn`,
tarball at `/-/archive/develop/mbdyn-develop.tar.gz` (27 MB):

```
apt-get install -y build-essential gfortran libblas-dev liblapack-dev autoconf automake libtool pkg-config
tar xzf mbdyn-develop.tar.gz && cd mbdyn-develop && ./autogen.sh
./configure --prefix=/usr/local --enable-shared --without-mpi --without-metis --without-suitesparse
make -j4 && make install && ldconfig
```

| what | measured |
|---|---|
| `make -j4` | **17 min 09 s** of wall clock (49 min 33 s of CPU, 4 cores) |
| `mbdyn -v` | `MBDyn - MultiBody Dynamics develop`, "terminated normally" |
| `tests/invdyn/eqreac/twomasses.mbd` | **runs** (the default naive solver, no optional library) |
| `tests/beam/rotordynamics.mbd` | refuses: *nox solver is not available* |
| `tests/invdyn/planar_3link.mbd` | refuses: *Umfpack solver not available* |

Two things that follow and that the adapter will hit. First, **the default build solves, but a good part of the test
suite asks for a linear solver this configuration does not have** -- `libsuitesparse-dev` plus `--with-umfpack` is
what closes the Umfpack gap, and `--with-trilinos` what closes nox; pick per benchmark rather than "install
everything". Second, **`--without-suitesparse` is not a real option** (`configure` warns "unrecognized options"), so
the line above reads as intent, not as a switch that changed anything: the build already came without it.

Code_Aster stays where it was: source only, and the toolchain is an order of magnitude larger than MBDyn's.

## COMSOL is out of scope, and says so

The interface does **not** pretend to cover COMSOL. There is no COMSOL implementation in this repository, and there
cannot be an honest one here: its Python coupling (`mph`, LiveLink) needs the commercial client installed and licensed,
and its model files are binary and proprietary, so nothing about it can be exercised or verified in this repository's
tests -- which is exactly the kind of claim this project does not make. A backend that cannot be run is worse than no
backend: it moves the failure from `check_environment()` to the middle of a run, which is the problem the contract
exists to fix.

Adding it later is one class and one registration, which is the point of the contract:

```python
from pinneapple_simulation.external_solvers import ExternalSolver, register_solver

class ComsolBackend(ExternalSolver):
    name = "comsol"
    kind = "comsol"
    def _requirements(self): ...     # the mph module, the licence, the client version
    def prepare(self, case): ...
    def _start(self, timeout): ...
    def _classify(self, handle, returncode): ...   # what the client's log says "finished" is
    def _results(self): ...

register_solver(ComsolBackend)
```

Until then `get_solver("comsol")` raises `KeyError` naming the backends that do exist, and `check_all()` reports those
six -- no silent absence.

## Writing a backend

Fill in five things and inherit the rest (`check_environment`, `status`, `cancel`, `wait` and the handle are written
once, in `ExternalSolver`): `_requirements`, `prepare`, `_start`, `_classify` and `_results`, plus the
`converged_markers` / `divergence_markers` that feed `classify_run`. The workflow step surface
(`pinneapple_core.workflows.adapters`) asks the same contract for its availability verdict, so a workflow step and the
library cannot disagree about whether a solver is installed.
