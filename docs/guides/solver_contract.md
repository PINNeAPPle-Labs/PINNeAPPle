# One contract for OpenFOAM, CalculiX and FEniCSx

`pinneapple_simulation.external_solvers.generic_contract` is the solver-neutral way to run a **native case** — a case
directory or deck a solver already understands — and get back a result whose shape does not depend on which solver ran
it. It is deliberately narrow: it does not translate a PDE or a mesh from one solver to another, and it says so in
its capability matrix instead of attempting it.

```python
from pathlib import Path
from pinneapple_simulation.external_solvers.generic_contract import (
    FieldRequest, SimulationSpec, simulate,
)

spec = SimulationSpec(
    "calculix", Path("runs/beam"), case="beam",
    requested_fields=(FieldRequest("stress", location="node", units="Pa"),),
)
result = simulate(spec)
result.status                 # Status.COMPLETED / PARTIAL / NOT_RUN / FAILED
result.artifact("frd")        # the path, or an error naming what the run did produce
result.provenance["checksums"]                  # sha256 of every artifact
result.provenance["request"]["digest"]          # what was asked, so two sides can compare
```

## The lifecycle

Every backend takes the same six steps, in this order, and `cleanup` runs in a `finally` — including when the request
was refused or the solver failed:

| step | what it does |
|---|---|
| `validate(spec)` | refuses the request when the backend cannot hold it, **before** anything executes |
| `prepare(spec, workspace)` | decides the command, its working directory and what it expects to find afterwards |
| `execute(prepared, context)` | runs it and keeps the log |
| `collect(run)` | finds the artifacts by name |
| `normalize(run, spec, artifacts)` | the result: typed status, checksums, and the declaration carried into provenance |
| `cleanup(run)` | after everything, with `run=None` when nothing was produced |

A `completed` run always carries something — an artifact, an in-process payload, or the fields asked for. A run that
produced nothing is a `SimulationError` with the reason, never an empty success. A run that produced its artifacts but
not the fields the spec requested is `partial`, and `provenance["claims"]` says which field is missing: "the solver
converged" and "the field was extracted" are two different claims.

## What each backend really holds

`support_matrix()` prints the table; it is generated from the adapters, not written by hand.

| backend | physics | dimensions | parallel | execution | field conversion |
|---|---|---|---|---|---|
| openfoam | native | 1, 2, 3 | none | subprocess | no |
| calculix | native | 1, 2, 3 | threads | subprocess | no |
| fenicsx | native | 1, 2, 3 | mpi | trusted in-process | no |

`physics="native"` means *the case's own solver and its own physics*, not "any physics". A spec that names another
physics, asks for more processes than the backend has a model for, declares a material law outside the backend's set,
or asks for multiphase/contact where the backend does not hold it, is refused with every reason in the message:

```
no backend can run this case (openfoam: OpenFOAM system/controlDict missing; calculix: Missing CalculiX input deck:
beam.inp; fenicsx: Provide a trusted dolfinx solve callable)
```

A missing binary is its own error, `SolverUnavailable`, and it means the case did **not** run.

## The native-case escape hatch

All three adapters run the case as it is. There is no hidden case generation on this path: what is in the workspace
is exactly what the solver reads, and `options` is the namespaced place for the solver's own switches
(`{"solver": "interFoam", "timeout": 7200}`), which the contract never guesses at. To build a case instead of running
one, use the builders (`pinneapple_neural.lpm_case`, `pinneapple_simulation.external_solvers.openfoam`,
`...freecad_openfoam`) and hand the finished directory to the adapter — a generated case is a case.

FEniCSx is different by nature: the solve is a trusted Python callable in this process, not a subprocess. It is **not**
a sandbox; run only callables you wrote.

## Environment

| backend | what must be on the machine | checked at |
|---|---|---|
| OpenFOAM | the solver binary on `PATH` (source the distribution's `etc/bashrc` first) | `validate` |
| CalculiX | `ccx` on `PATH` (the repo also runs it through `pinneapple_simulation.external_solvers.calculix.runner`) | `execute` |
| FEniCSx | `dolfinx` importable, plus the callable you pass | `validate` |

Licences are the solvers': OpenFOAM is GPL-3.0, CalculiX is GPL-2.0, FEniCSx is LGPL-3.0. This library invokes them as
separate programs (or, for FEniCSx, imports it) and claims nothing about them beyond the interface above.

## Metadata survives the run

The metadata a solver loses is the metadata that decides whether two results may be compared. The spec declares it and
`provenance["request"]` carries it into the result: reference frame, geometry (path, units, dimension), mesh (dimension,
regions and their kinds), the unit of every material property, the sampling **location** of every requested field
(node, cell, face, quadrature), the transient window and its averaging window, and the resources asked for. Two runs
whose `digest` differs are two different questions.

The comparison itself is `pinneapple_analysis.spatial_sampling` and
`pinneapple_simulation.external_solvers.field_contract`; a change of origin, of sampling location or of averaging
window makes them refuse the comparison rather than report a number that means nothing.
