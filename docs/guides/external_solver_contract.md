# External solvers: one interface, ten backends, and what is out of scope

OpenFOAM, CalculiX, a commercial CAE platform, FEniCSx and a numerical-computing environment arrived in this library one at a time, each with its own case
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

## The ten backends

| key | wraps | needs |
|---|---|---|
| `openfoam` | `openfoam.campaign`, `openfoam.field_reader` | an OpenFOAM environment: the probe sources the `bashrc` (the step's, `FOAM_BASHRC`, or one found under `/usr/share/openfoam`, `/opt/openfoam*`, `/Volumes/OpenFOAM*`) and asks it for the executables and the version, because a distribution package puts `blockMesh` on `PATH` but the binaries only run with the environment loaded |
| `calculix` | `calculix.inp`, `calculix.frd`, `calculix.runner` | `ccx` on `PATH` or Docker for the bundled image (no licence -- CalculiX is GPL); a `.frd` holding non-finite displacements is reported `diverged` even when the exit code is 0 |
| `fenicsx` | `numerical_solvers.fenics_bridge` | DOLFINx 0.8 to 0.11 (see below) or legacy FEniCS; plane elasticity and steady conduction |
| `ansys-fluent` | `ansys.runner`, `ansys.journal_builder` | the `fluent` launcher **and a licence** (`ANSYSLMD_LICENSE_FILE` or `LM_LICENSE_FILE`) -- the licence is part of the environment verdict, not a surprise at start |
| `matlab` | `matlab.runner`, `matlab.mat_io` | `matlab` on `PATH`; the licence is checked by the launcher, so that requirement is reported as unverified rather than as a pass |
| `solid-fem` | `numerical_solvers.solid_fem` | nothing: it solves in this process (8-node hexahedra with incompatible modes, the element Abaqus calls C3D8I) |
| `mbdyn` | `external_solvers.mbdyn` (the `.mbd` writer and the `.mov` reader) | `mbdyn` on `PATH` **or a whole command line** in `PINNEAPPLE_MBDYN` -- a rigid-body solver with no package for macOS, conda-forge or Ubuntu 24.04 normally lives in a VM or a container, and a command is what such a solver can be pointed at; it takes a `SolverCase.pendulum` and judges the period against `T = 4 sqrt(L/g) K(sin(theta0/2))` (see below) |
| `su2` | `external_solvers.su2` (the `.cfg` writer and the `history.csv` reader) | the `SU2_CFD` binary -- `$SU2_RUN`, `PATH`, or `~/su2/bin` from the official release (there is no conda package for macOS); it takes a `SolverCase.compressible_airfoil` and a `.su2` mesh, and the lift is judged against `Cl = 2*pi*alfa/sqrt(1-M^2)` |
| `elmer` | `external_solvers.elmer` (the `.sif` writer, the Elmer-format mesh writer and the `SaveLine` reader) | the `ElmerSolver` binary -- `$ELMER_HOME/bin`, `PATH`, or `/opt/elmer/bin`, or a whole command line in `PINNEAPPLE_ELMER` (the container route); it takes a `SolverCase.conduction` or a `SolverCase.plane_cantilever` and writes the mesh itself, so no `ElmerGrid` is needed. **Not run here** -- see the evaluation below |
| `moose` | `external_solvers.moose` (the block-syntax `.i` writer and the `CSV` reader) | a MOOSE app (`moose-opt`, or any `<app>-opt` through `PINNEAPPLE_MOOSE`); it takes a `SolverCase.conduction`, writes framework-only objects, and reads the postprocessors back. **Not run here** -- see the evaluation below |
| `anuga` | `external_solvers.anuga_flood` (writes the case, runs it in a process of its own, reads the depth) | the `anuga` package (`pip install "pinneapple[anuga]"`); it takes a `SHALLOW_WATER` `SolverCase`: rain and tide over a terrain. `max_depth` covers the outputs and the changes of the rain, so it can exceed the maximum of `depth_history`. Checked by still water over an uneven bed and by the volume of the rain |

The same neutral case goes through more than one backend: a 1 x 0.1 x 0.1 m steel cantilever under a 1 kN tip load
returns **0.9937** of the Timoshenko tip deflection through CalculiX (C3D20R) and **0.9894** through the in-process
FEM (C3D8I equivalent) -- same schema, provenance naming each backend and its version, 0.6 % apart.

The compressible one is checked against a closed form too: the NACA 0012 inviscid TestCases mesh at M 0,5 and 2
degrees returns **CL 0.27235** through SU2 against **0.2533** from thin-airfoil theory with Prandtl-Glauert (7,5 %,
and the theory is a lower bound because it ignores thickness), with **CD 0.0014** -- numerical entropy production,
which is what an Euler solution's drag is in 2-D. The band is declared in the case, and `thin_airfoil_cl` says when the
closed form stops describing the flow (M above 0,7 or a large angle).

## MBDyn: a solver outside the filesystem, and a reference that is not the textbook one

MBDyn is the backend that is not about fields: `SolverCase.pendulum` gives a multibody solver a length, a mass,
gravity and a release angle, and the answer read back is a **trajectory**, not a grid.

The closed form is the interesting part. The textbook `2*pi*sqrt(L/g)` is the **zero-amplitude limit**; at five
degrees the exact period, `T = 4 sqrt(L/g) K(sin(theta0/2))`, is **0,048 % longer**. That is the same order as the
error being measured, so a backend judged against the textbook would be judged by an approximation coarser than
itself. Both numbers come out of `SolverResults.scalars` with their names, and the difference between them sits next
to the error.

| measured 01/12/2026, L = 1 m, g = 9,80665 m/s2, 5 degrees, dt = 1 ms | |
|---|---|
| MBDyn period | **2,007371 s** |
| exact (elliptic integral) | 2,007365 s |
| **error** | **0,0003 %** |
| textbook formula | 2,006409 s -- 0,048 % away from the exact one |

Where the binary lives: MBDyn is not packaged for macOS, for conda-forge, or for Ubuntu 24.04 (`apt-cache` finds
neither `mbdyn` nor `code-aster` with every component enabled), so it is a **source build** -- measured at 17 min 09 s
of `make -j4` (49 min 33 s of CPU) on four cores, from the upstream tree at `public.gitlab.polimi.it/DAER/mbdyn`:

```
apt-get install -y build-essential gfortran libblas-dev liblapack-dev autoconf automake libtool pkg-config
./autogen.sh && ./configure --prefix=/usr/local --enable-shared --without-mpi --without-metis
make -j4 && make install && ldconfig
```

(the default build solves; part of MBDyn's own test suite asks for a linear solver it does not have -- `umfpack`
needs `libsuitesparse-dev` and `--with-umfpack`, `nox` needs `--with-trilinos`. `tests/invdyn/eqreac/twomasses.mbd`
runs as built.)

Because such a solver usually lives outside this filesystem, `check_environment()` looks for a **command**, not a
path:

```
export PINNEAPPLE_MBDYN="limactl shell opm -- mbdyn"       # or any wrapper that stages the case
```

and `scripts/mbdyn_remoto.sh` is the wrapper this repository measured with: it copies the case into a Lima VM, runs
it, brings the artefacts back, and returns the solver's exit code -- which is what the contract uses to decide whether
the run finished.

## Code_Aster: the one that is a platform, not a program

Code_Aster is not written, and this section is why, so that the next person does not spend a day finding out.
Code_Aster is EDF's finite-element solver (GPL, the reference code of the French nuclear industry) and its value is
not mesh size: it is the **behaviour-law catalogue** -- creep, damage, thermal fatigue, reinforced concrete -- validated
against tests and against RCC-M. Where the contract asks for linear elasticity or steady conduction, CalculiX already
answers and is packaged; Code_Aster earns its place the day the question is a material law.

**It is packaged nowhere.** Measured 01/12/2026: `brew search code-aster` finds nothing, `apt-cache search code-aster`
on Ubuntu 24.04 with every component enabled finds nothing, and conda-forge has no package. That is the same answer
MBDyn gave -- and the answer is where the similarity ends:

| | MBDyn | Code_Aster |
|---|---|---|
| what it is | one executable | a platform: solver + its own Python + `as_run` + MED/HDF5 + the behaviour-law catalogue |
| build from source | **17 min 09 s** of `make -j4` (measured), one `./configure` | hours, and it routinely breaks: gfortran + BLAS/LAPACK + METIS + Scotch + PT-Scotch + MUMPS + HDF5 + MED + TBB |
| the case | a text `.mbd` in, a text `.mov` out | a `.comm` command file in a study directory, a **MED** (HDF5) mesh in, a `.rmed` out |
| what a backend needs | read a text trajectory | write MED, template `.comm`, read `.rmed` |
| what it took here | one day, 12 tests, 0.0003 % against the exact period | not started: the I/O is the work, not the solver call |

**The route would be a container, except that on this machine there is none that runs.** Salome-Meca ships as a
container, and the plan was to reuse the Lima VM that runs OPM Flow natively (arm64, and it does pull from `docker.io`).
Measured 01/12/2026 on Docker Hub, that plan does not close:

* **no image publishes an arm64 tag.** `simvia/code_aster` (18.1.0), `jesusbill/code_aster`,
  `sanzoghenzo/code-aster`, `qarnotlab/code_aster` (14.6), `tefe/salome-meca` (2021) and `ibsim/vl_salomemeca` are
  amd64 only -- they would run under QEMU user emulation, which for a FEM solve is a way to *check* a case, not to
  produce results;
* **the one image that claims arm64 does not work.** `openeuler/code_aster` -- same organisation as the
  `openeuler/elmer` this project verified on 30/11/2026 -- pulled in 29 s and turned out to be a **2017 source tree
  with a `waf configure` and 7 898 object files, and zero shared objects**: no `as_run`, no `run_aster`, nothing
  linked. It is an interrupted build, not an installation. (`/opt/python27` is there, which is what a 2017 tree
  expects.)

So the options that remain are the two that are actually expensive: install `qemu-user-static` in the guest and run
an amd64 image emulated, or build from source -- hours, and the dependency list above is the reason. What does **not**
change is the size of the backend once a binary exists: the neutral `SolverCase` carries a structured grid, not a MED
file, so the backend has to write one (h5py or medcoupling), template the physics into `COMMANDES`
(`STAT_NON_LINE`, `THER_LINEAIRE`), and read the results back from an HDF5 `.rmed` into the same schema the other
backends fill. That is a week for the first physics, against a day for MBDyn -- a week worth spending when a client
asks for a justification in EDF's own terms, and not before.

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
solver exists to run it is the failure a commercial multiphysics platform paragraph below describes -- `check_environment()` would report a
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

## a commercial multiphysics platform is out of scope, and says so

The interface does **not** pretend to cover a commercial multiphysics platform. There is no a commercial multiphysics platform implementation in this repository, and there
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
ten -- no silent absence.

## Writing a backend

Fill in five things and inherit the rest (`check_environment`, `status`, `cancel`, `wait` and the handle are written
once, in `ExternalSolver`): `_requirements`, `prepare`, `_start`, `_classify` and `_results`, plus the
`converged_markers` / `divergence_markers` that feed `classify_run`. The workflow step surface
(`pinneapple_core.workflows.adapters`) asks the same contract for its availability verdict, so a workflow step and the
library cannot disagree about whether a solver is installed.

## Abaqus, a commercial CAE platform, SU2, Elmer and MOOSE: what exists, what was measured, and what is missing

PINNeAPPle#73 asked for connectors for five more solvers. Two of them are backends of the contract now (`elmer`,
`moose`); the other three were already partly in the repository, each for a different reason, and the honest answer is
different for each. Everything below carries its evidence -- a file, a command, or a measurement with its date -- so
that the next person does not have to guess which claims were run and which were read.

| solver | what exists today | what was measured, and where | what is still missing |
|---|---|---|---|
| SU2 | `external_solvers/su2.py` (`.cfg` writer, `history.csv` reader) and the `su2` backend | **it runs on this machine**: `[ok] SU2_CFD: ~/su2/bin/SU2_CFD`, `v8.6.0 'Harrier'` from `check_all()`; lift within 7,5 % of thin-airfoil theory (below) | nothing to make it a connector. The gap is the theory's, not the backend's |
| Abaqus | `cfd_formats/abaqus_reader.py`: a `.inp` reader (open keyword format, parsed directly) and an `.odb` **bridge** through Abaqus's own Python | the `.inp` path is exercised by `tests/test_cfd_format_readers.py`; the `.odb` path cannot be, here: **no Abaqus** | a licence, and then the `.inp` *writer* a backend would need. The `.odb` has no public specification, so there is no reader to write |
| a commercial CAE platform | `ansys/journal_builder.py`, `ansys/runner.py` and the `ansys-fluent` backend | `check_all()` today: `[missing] fluent`, `[missing] a commercial CAE platform licence` -- two of three requirements | a licence: the journal and the launcher are written and the verdict is honest, but nothing has run |
| Elmer | `external_solvers/elmer.py` (`.sif` writer for conduction and elasticity, Elmer-format mesh writer, `SaveLine` reader) and the `elmer` backend | the writers and the reader, by `tests/test_solver_contract_elmer.py`; **the solver never ran here** (no binary, no Docker daemon) | one run. The conduction case is judged by `conduction_profile`, the elasticity case by the beam -- and the 2-D hypothesis has to be read off that run |
| MOOSE | `external_solvers/moose.py` (block-syntax `.i` writer, `CSV` reader) and the `moose` backend | the writer, the reader and the closed-form extremes, by `tests/test_solver_contract_moose.py`; **the app never ran here** (MOOSE is not distributed as a binary) | one run. It can only answer with postprocessors, so a field needs Exodus, which this repository does not read |

### SU2: the one that runs, and the number it produces

`pinneapple_simulation/external_solvers/su2.py` writes the `.cfg` an Euler case is (free-stream Mach, angle of attack,
the marker names of the user's mesh) and reads `history.csv` back by **column name**, because `HISTORY_OUTPUT` changes
the order. Measured on 01/12/2026 on the NACA 0012 inviscid mesh of the `su2code/TestCases` repository (5 233 points,
10 216 elements) at M 0,5 and 2 degrees:

| | |
|---|---|
| `CL` through SU2 | **0,27235** |
| `Cl = 2*pi*alfa/sqrt(1-M^2)` (thin symmetric profile, Prandtl-Glauert) | **0,2533** |
| error | **7,5 %**, and the theory is a *lower* bound because it ignores thickness |
| `CD` | **0,0014** -- numerical entropy production: an Euler solution has no drag in 2-D |

The band (15 %) and the range in which the closed form describes the flow (M below 0,7, small angle) are declared in
`su2.thin_airfoil_cl`, not tuned: a 40 % error above M 0,7 would be the model's, not the solver's.
`tests/test_solver_contract_su2.py::test_the_euler_case_reproduces_thin_airfoil_lift` is the whole case and it runs
wherever the binary and the mesh exist -- on this machine it does.

### Abaqus: the `.inp` is a format we can read, the `.odb` is not

Two different problems, and the module says so in its own docstring:

* **`.inp`** is a plain, publicly documented text keyword format (`*NODE`, `*ELEMENT`, materials, steps).
  `read_abaqus_inp_mesh` parses it directly and `tests/test_cfd_format_readers.py` exercises it with a fixture. There is
  no Abaqus needed for this half, and there is no Abaqus here.
* **`.odb`** is a proprietary binary with **no public specification**: the only thing that can read it correctly is
  Abaqus's own interpreter with its `odbAccess` module. `export_odb_fields` therefore shell-launches
  `abaqus python _abaqus_odb_export_script.py '<json args>'`, which runs *inside* that interpreter (an external process,
  never imported by this library) and writes JSON that the caller turns into `.npz`. Without a licensed installation
  there is nothing to run, so there is no backend: `solver_names()` has no `abaqus` in it.

What a backend would need, in order: the licence, an `.inp` **writer** for a neutral `SolverCase` (the reader exists;
the writer does not -- `calculix.inp.write_inp` writes a CalculiX deck, which is a different product's file), and then
the same `results()` path through the `.odb` bridge. The first two are a day; the third is why the `.odb` half is a
bridge and not a parser.

### a commercial CAE platform: written, and the whole question is a licence

`ansys/journal_builder.py` turns a `FluentCaseConfig` into a journal and `ansys/runner.py` launches
`fluent <precision> -g -i run.jou`; the `ansys-fluent` backend wraps both and puts the licence **inside the environment
verdict** instead of letting it fail at start. Measured on this machine today:

```
[missing] fluent: a commercial CAE platform executable 'fluent' was not found on PATH ...
[?] a commercial CFD solver version: read from the launcher's banner when it runs
[missing] a commercial CAE platform licence: no ANSYSLMD_LICENSE_FILE or LM_LICENSE_FILE in the environment
```

So: two of three requirements missing, the version requirement honestly unverified, and no run to report. This is the
same verdict as Elmer and MOOSE and for a reason this repository cannot fix -- a licence -- which is exactly the case
the contract's `check_environment` was built for.

### Elmer: written, with the syntax declared, and not run here

`external_solvers/elmer.py` writes two cases from the neutral description -- steady heat conduction
(`-div(k grad T) = source`, two prescribed temperatures) and linear elasticity (`Youngs the reference operator framework`, `Poisson Ratio`, a
clamped side and the uniform load as the body force `q/h`) -- and writes the **mesh** in Elmer's own format
(`mesh.header`, `mesh.nodes`, `mesh.elements`, `mesh.boundary`, `mesh.names`), so no `ElmerGrid` stands between the case
and the solve and the body/boundary numbering is ours to state. The result comes back from the `SaveLine` solver's
`.dat` dump, and the conduction case's profile is measured against `conduction_profile` in `results()` itself
(`erro_max`, `erro_pct`).

What is measured and what is declared:

| | source |
|---|---|
| the block structure (`Header` / `Simulation` / `Body` / `Equation` / `Solver` / `Boundary Condition`), `ALL DONE` as the end marker | the Studio's case, which inherited the structure from Elmer's own `fem/tests/mgdyn2D_steady_wire`; `ALL DONE` was **measured** on the run below |
| the mesh file format (404 = quad, 202 = line), the `SaveLine` column order (three integers, `x y z`, then the fields), `Procedure = "SaveData" "SaveLine"` | **measured** on Elmer 26.2 in the `openeuler/elmer` image on 30/11/2026 by this project's Studio (`pinneapple-studio`, `app/gemeo/elmer.py`, recorded in `benchmarks/lpm_fila.py` item 8) |
| `HeatSolve`/`HeatSolver`, `Heat Conductivity`, `Heat Source`, `Temperature`; `StressSolve`/`StressSolver`, `Youngs the reference operator framework`, `Poisson Ratio`, `Stress Bodyforce 1`, `Displacement 1` | Elmer's own documentation of those keywords -- **not** confirmed against a run here |

Why it was not run, measured on 10/12/2026:

* `brew search elmer` on this Mac finds only `elm`; on the Ubuntu 24.04 VM that runs OPM Flow (`limactl list`: `opm
  Running`, with `flow` at `/usr/bin/flow`), `apt-cache policy elmer elmerfem` finds no candidate and `apt-cache search
  elmer` returns a Perl module;
* `limactl shell opm -- command -v ElmerSolver docker moose-opt` prints nothing;
* on the Mac `docker info` exits 1 -- the CLI is installed, the daemon is not reachable.

So the container route is the one the verdict names, and the fix carries the image and the path inside it:

```
docker run --rm -v <workdir>:/case -w /case openeuler/elmer /opt/elmer/bin/ElmerSolver case.sif
```

`PINNEAPPLE_ELMER` takes that whole line (with `{workdir}` replaced by the run directory), so the container is reached
*through* the contract rather than around it, and `check_environment()` reports it as the executable it found.
`tests/test_solver_contract_elmer.py` exercises the writer, the reader and the pipeline with a stub solver, and its
docstring says in plain words that the stub measures the reader and not a solver; the real run is a separate test,
skipped where the binary is absent -- which is here.

### MOOSE: written, and narrower than Elmer by construction

`external_solvers/moose.py` writes the block-syntax input of the same conduction case using **framework objects only**
-- `Diffusion` with the material property `coef`, `BodyForce` for the source, `DirichletBC`, `NodalExtremeValue`,
`GeneratedMesh`, `CSV` with an explicit `file_base` -- so a build without the `heat_conduction` module can run it, and
the CSV name does not depend on what the app would have chosen by itself. The reader takes the CSV by **column name**
and refuses a header that does not match the data.

It is narrower than Elmer in one way that matters: the CSV carries **postprocessors, not fields**, so `results()`
reports `T_min`/`T_max` and the closed-form extremes beside them (`conduction_extremes`, with `erro_T_min` /
`erro_T_max`) and no field. A field from MOOSE is an Exodus file, which this repository does not read -- and does not
pretend to. It also declares **no end marker**, because none was measured here: a run is judged by a numerical-computing environment rule, exit
0 *and* the CSV the case declares, written.

Why it was not run, measured on 10/12/2026: `brew search moose` finds no formula (only `morse`, `goose`, `moor`, `moon`),
and `apt-cache search moose` on Ubuntu 24.04 finds Perl's `Moose` -- a different project with a confusingly similar name
-- and nothing else. MOOSE is not distributed as a binary at all: it is the framework, built from source with libMesh
and PETSc, and an app on top of it. `PINNEAPPLE_MOOSE` therefore takes the app's command line, which is what a build tree
can actually be pointed at.

### What the next run has to settle

For both new backends the first machine with the binary settles the same three things, in this order: does the case
start at all (a wrong keyword is a run that stops, and its log says which line); does the conduction profile land on
`conduction_profile` (`erro_pct` is in `results()` already); and, for Elmer's elasticity case, does the deflection match
the beam -- which also says which 2-D hypothesis the solver took, and is why that case ships without a reference number
instead of with a guessed one.

## Splash-CFD: local file utilities, not an execution backend

Status inventory for [#4039](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/4039),
reviewed against `c18ec90ab2f276797af0bbbfd0b9e38fee3a56fe` on 2026-12-26.
Splash describes its desktop software as an OpenFOAM workflow interface, not a separate numerical solver.
The existing [OpenFOAM case guide](openfoam_native_cases.md) covers PINNeAPPle's supported native case
entry points. Ordinary OpenFOAM file interchange is distinct from compatibility with a partner container,
service or API; one does not establish the other.

| Existing local source | Evidence and limit |
| --- | --- |
| [Archive reader](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/c18ec90ab2f276797af0bbbfd0b9e38fee3a56fe/src/pinneapple_data/adapters/splash_archive_adapter.py) | Describes loading local `.splash` archives using existing OpenFOAM readers, and records that it was promoted from the downstream `splash-pinneapple` project. |
| [Archive packer and integrity helpers](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/c18ec90ab2f276797af0bbbfd0b9e38fee3a56fe/src/pinneapple_simulation/external_solvers/openfoam/splash_packer.py) | Documents local archive creation and integrity inspection. Its docstring says the container was inferred from an externally produced archive, not an official specification. |
| [Existing fixture tests](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/c18ec90ab2f276797af0bbbfd0b9e38fee3a56fe/tests/pinneapple_simulation/test_splash_packer.py) | Describes file packaging and integrity checks using a fake case directory, without OpenFOAM installed. These tests were not rerun for this documentation inventory. |

**Provenance review required.** The reader's introduction is visible in
[8e46894](https://github.com/PINNeAPPle-Labs/PINNeAPPle/commit/8e4689437108999a62f828658ef2be56771580f7),
and the packer's in [8d94ec9](https://github.com/PINNeAPPle-Labs/PINNeAPPle/commit/8d94ec949a5caafe1833b859524cc63f6173defc).
Their presence in the tree is not evidence of partner endorsement, an official container contract, or permission
for an expanded integration. The reviewed [repository licensing policy](../licensing.md) calls for source
attribution and compatible terms; maintainers should confirm the downstream source provenance, the applicable
rights for the container format, and any required notices before further integration. This note records questions,
not a determination of licence compatibility or a change to the dependency licence record.

The upstream [desktop source licence](https://github.com/cfddose/Splash/blob/657ce930b10d8b3a3c0b08a26608539cfdf2bea1/LICENSE)
contains LGPL v3.0. The [Splash public terms](https://www.splash-cfd.com/terms) reviewed here (version 2026-09-29,
sections 5 and 6) distinguish the desktop-source licence from hosted service rights, assert rights in container
formats and documentation, and restrict reverse engineering of the hosted service and certain commercial uses.
The terms also distinguish educational and commercial service plans. A public desktop-source licence or existing
local file utility does not by itself establish permission for cloud access, partner APIs, redistribution, or
commercial service use. Confirm the applicable terms, authorized interfaces and any partner agreements before
such work; this note neither grants nor asserts those permissions.

**NOT_RUN / NOT_CONFIRMED:** no partner-verified archive round trip, official format/version contract,
authorized API/cloud execution, reverse exchange of models, or independent physical validation was established
in this documentation inventory. Existing local file-utility code is not a claim of bidirectional product
interoperability. Do not list Splash as a verified solver backend based on this inventory.
