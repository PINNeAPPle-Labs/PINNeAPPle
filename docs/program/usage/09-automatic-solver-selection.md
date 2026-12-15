# 09 — Automatic solver selection

`pinneapple_physics.solver_selection.select(spec)` answers one question with two possible endings and no third:
**a choice with its reason**, or **a refusal with every reason**. It runs the consistency pass first, so a
specification that cannot be solved never gets a confident recommendation; then it drops the families whose own
citation refuses the *case* (not only the equation family); then it ranks what is left against two pieces of
evidence — what is **measured** on this machine and what the catalogue will vouch for. `available()` is the probe
behind the first.

## Template

```python
import pinneapple as pp
from pinneapple_physics.solver_selection import available, select

print(available())
choice = select(pp.get_preset("poisson_2d"))
print(choice.status, choice.chosen, choice.candidates, choice.evidence)
print(choice.rationale[:96])
for note in choice.notes:
    print("note:", note[:96])
```

**What to expect.**

```
{'openfoam': True, 'calculix': True, 'su2': True, 'elmer': False, 'gmsh': True, 'dolfinx': False, 'fenics': True, 'pinn': True, 'numerical_solvers': True}
ok fem ('fem', 'fdm', 'pinn') (('fem', 'validated'), ('fdm', 'validated'))
spec.pde.kind='poisson' (dim=2) matches fem's documented scope (fem.py FEMSolver docstring: 'poi
note: spectral (FFT-based) also covers periodic-BC Poisson problems but is never auto-recommended here
note: recorded evidence — fem: validated (S2)
note: absent on this machine: dolfinx, elmer
```

`available()` asks each backend's own probe — `ccx_executable()` for CalculiX, `foam.command()` for OpenFOAM,
`find_binary()` for SU2 and Elmer — so the answer is the one the runner will act on, not what happens to be on
`PATH`. That is why `calculix` and `su2` read `True` above on a machine where the older path-only probe read
`False`: `ccx` is installed outside `PATH`, in `~/ccx-env`, and `SU2_CFD` in `~/su2/bin`, which are exactly the
places `run_ccx` and the SU2 runner look. The families that do read `False` are the ones absent from everywhere the
library looks. The importable packages
(`gmsh`, `dolfinx`, `fenics`) are still answered by an import. `candidates` begins with the choice; `evidence`
carries the catalogue status of each candidate; and `notes` keeps the orchestrator's own caveat (the spectral
families are never auto-recommended because a `ProblemSpec` cannot say whether the boundary conditions are
periodic). An absent backend is a note, never a candidate.

Two refusals, and the reason each one exists:

```python
import dataclasses

import numpy as np

import pinneapple as pp
from pinneapple_physics.pde_environment.conditions import ConditionSpec
from pinneapple_physics.pde_environment.spec import PDETermSpec, ProblemSpec
from pinneapple_physics.solver_selection import select

# 1. a specification that contradicts itself: dim says 3, two spatial axes are declared
broken = ProblemSpec(name="broken", dim=3, coords=("x", "y"), fields=("u",),
                     pde=PDETermSpec(kind="poisson", fields=("u",), coords=("x", "y")),
                     conditions=(ConditionSpec(name="wall", kind="dirichlet", fields=("u",)),))
refusal = select(broken)
print(refusal.status, refusal.chosen, refusal.refusals[0])

# 2. compatibility before ranking: fdm3d documents "Dirichlet zero on all six faces" and refuses any other wall
spec = pp.get_preset("transient_heat_3d")
hot = dataclasses.replace(spec, conditions=tuple(
    dataclasses.replace(c, value_fn=lambda x, ctx, _v=300.0: np.full((x.shape[0], 1), _v))
    if c.name == "T_boundary" else c
    for c in spec.conditions))
cold_choice, hot_choice = select(spec), select(hot)
print(cold_choice.chosen, "->", hot_choice.chosen, hot_choice.candidates)
print(dict(hot_choice.excluded)["fdm3d"])
```

**What to expect.**

```
refused None error: dim is 3 (spatial) but 2 spatial coordinate(s) are declared (x, y; all coordinates: x, y) [dim]
fdm3d -> pinn ('pinn',)
holds every wall at zero and refuses any other wall by name, and condition 'T_boundary' asks for 300
```

The hot wall rules out four families (`fdm3d`, `wave2d_fdm`, `wave3d_fdm`, `darcy2d_fvm`) *before* the ranking, and
the exclusion says what the case asks for rather than only that a family was dropped; the remaining candidate is
`pinn`. The first case is the one the phase is built around: ranking a specification that contradicts itself
produces a confident answer to the wrong question, so it is refused with the reasons listed.

## Where it lives

- `pinneapple_physics/solver_selection.py` — `select`, `available`, `Selection`, `Evidence`, `evidence_table`,
  `REQUIREMENTS`.
- `pinneapple_analysis/verification/solver_orchestration.py` — `select_solver_family` and the documented scope per
  family that the ranking reads (`_CLASSICAL_SOLVER_SCOPE`).
- `pinneapple_physics/pde_environment/consistency.py` — the pass that runs first.
- `pinneapple_physics/pde_environment/identifiability.py` — the second specification pass.
- `pinneapple_catalog/method_status.json` — the record behind `evidence_table()`.
- `pp.recommend()` and `pinneapple_advisor` — the higher-level doors onto the same choice.
- Tests: `tests/test_solver_selection.py` (31).
