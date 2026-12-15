# 05 — Unified Problem Specification

A case described once, in one vocabulary, and **checked before anything expensive starts**. `pp.problem` is the
door onto `pinneapple_core.ontology` (axes with units, fields, materials, `extra="forbid"`), and it carries the two
passes that decide whether a specification is solvable as written: `check`/`require_consistent` (a
self-contradictory case) and `analyse`/`require_identifiable` (a field nothing determines). Both run inside
`pp.solve` as a precondition, so a wrong spec is a refusal with reasons and not a training run that converges to
the wrong answer. `pp.equations` binds the symbolic compiler that turns the equation text into residuals.

## Template

```python
import dataclasses

import pinneapple as pp
from pinneapple_physics.pde_environment.conditions import ConditionSpec
from pinneapple_physics.pde_environment.spec import PDETermSpec, ProblemSpec

wall = ConditionSpec(name="wall", kind="dirichlet", fields=("T",), selector_type="tag",
                     selector={"tag": "wall"}, value_fn=lambda points: 0.0, weight=1.0)
spec = ProblemSpec(name="bar, steady conduction", dim=2, coords=("x", "y"), fields=("T",),
                   pde=PDETermSpec(kind="laplace", fields=("T",), coords=("x", "y")),
                   conditions=(wall,), domain_bounds={"x": (0.0, 1.0), "y": (0.0, 1.0)})

print("consistent:", pp.problem.check(spec), "| well posed:", pp.problem.analyse(spec).well_posed)

# the same case with the condition attached to a field the problem does not solve for
orphaned = dataclasses.replace(spec, conditions=(dataclasses.replace(wall, fields=("q",)),))
print(pp.problem.analyse(orphaned).describe())
for finding in pp.problem.check(orphaned):
    print(finding.severity, "|", finding.message[:88])
try:
    pp.problem.require_identifiable(orphaned)
except pp.problem.UnderDetermined as refusal:
    print("refused:", type(refusal).__name__)
```

**What to expect.**

```
consistent: [] | well posed: True
under-determined: T
warning | names 'q', which is not a declared field (T): a flux, a coefficient or a ref
warning | 'T' is solved for by the PDE and no condition names it; legal for a coupled sys
refused: UnderDetermined
```

The two conditions the problem names are separated on purpose: `check` is a flat pass over the spec's own
consistency and it **only warns** here — a coupled system legitimately closes a variable without a condition that
names it. `analyse` is the structural question (*is `T` connected, through the coupling the PDE declares, to a
field a condition names?*) and it answers with a refusal. Neither is a rank test: whether a component has
*enough* conditions needs the discretised operator, and the compiler owns it.

The ontology side refuses a bad record at construction, before any of the above:

```python
import pinneapple as pp

case = pp.problem.PhysicalSystem(
    name="plate, forced convection",
    domain=pp.problem.Domain(axes=[pp.problem.Axis(name="x", unit="m", bounds=(0.0, 1.0))]),
    fields=[pp.problem.Field(name="T", unit="K", axes=["x"], role="solution")],
    materials=[pp.problem.Material(name="steel", properties={"k": 45.0}, units={"k": "W/(m*K)"})],
)
print(case.name, [field.name for field in case.fields], case.materials[0].properties["k"])

try:
    pp.problem.PhysicalSystem(
        name="plate", domain=pp.problem.Domain(axes=[pp.problem.Axis(name="x", unit="m", bounds=(0.0, 1.0))]),
        fields=[pp.problem.Field(name="T", unit="K", axes=["z"], role="solution")])
except Exception as refusal:
    print("refused:", str(refusal).splitlines()[1].strip())
```

**What to expect.** `plate, forced convection ['T'] 45.0`, then a `ValidationError` whose message says field `T`
names axis `z` and the domain declares only `x` — the cross-reference is settled at construction, not three stages
later. Anything misspelled is an error too: every model in the ontology is `extra="forbid"`, and a property with
no unit in the material's `units` map is refused outright.

## Where it lives

- `pinneapple/problem.py` — the namespace: the thirteen ontology concepts, `check`, `require_consistent`,
  `analyse`, `require_identifiable`, `UnderDetermined`, `InconsistentProblem`.
- `pinneapple_core/ontology.py` — `Domain`, `Axis`, `Field`, `Parameter`, `Material`, `PhysicalSystem`,
  `from_problem_spec`.
- `pinneapple_physics/pde_environment/consistency.py` — the before-execution pass: errors block, warnings do not.
- `pinneapple_physics/pde_environment/identifiability.py` — the coupling graph, `Component`, `Identifiability`.
- `pinneapple_physics/pde_environment/spec.py`, `conditions.py` — `ProblemSpec`, `PDETermSpec`, `ConditionSpec`.
- `pinneapple/equations.py` — `SymbolicPDE`, `DirichletBC`/`NeumannBC`/`PeriodicBC`/`HardBC`, `pde_from_sympy`,
  `auto_residual` (a restricted grammar, never `eval`).
- Tests: `tests/test_identifiability.py`, `tests/test_problem_consistency.py`, `tests/test_namespace_facades.py`.
