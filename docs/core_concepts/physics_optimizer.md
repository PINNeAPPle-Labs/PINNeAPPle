# PhysicsOptimizer

`PhysicsOptimizer(parameters, objective, constraints)` (`pinneapple_core.optim`, also `pp.PhysicsOptimizer`) states a
constrained design or calibration problem once and solves it with any of six methods. Every method returns the same
`OptimizeResult` (parameters, value, largest constraint violation, feasibility, evaluations, family, history, time).

```python
from pinneapple_core.optim import PhysicsOptimizer, eq, ineq

opt = PhysicsOptimizer({"a": (0.5, 2.0, 1.6), "b": (0.5, 2.0, 0.8)},         # name: (lo, hi, start)
                       objective=lambda x: -rigidity(x),                     # torch function of the vector x
                       constraints=[eq(lambda x: x[0] * x[1] - 1.0)])        # a*b = 1
opt.minimize("slsqp")                     # or "adjoint", "penalty", "augmented_lagrangian", "differential_evolution", "bayesian"
opt.compare()                             # all of them on the same problem
```

| Method | Family | Needs |
|---|---|---|
| `slsqp` | sequential quadratic programming with autograd gradients of objective and constraints | torch objective |
| `adjoint` | the same SQP with the objective gradient you supply (an adjoint solve, `implicit_solve`, `torch.func.grad`) | `grad=` |
| `penalty` | projected Adam on the objective plus a growing quadratic penalty | torch objective |
| `augmented_lagrangian` | projected Adam with multiplier updates, so constraints are met exactly | torch objective |
| `differential_evolution` | population search; equality constraints as a thin band of width `tol/2` | nothing |
| `bayesian` | Gaussian-process expected improvement times the probability of feasibility, one GP per constraint | nothing |

Constraints are `ineq(fn)` for `fn(x) <= 0` and `eq(fn)` for `fn(x) == 0`; a function may return a vector. With
`backend="numpy"` the functions are plain numpy and gradient methods use finite differences; `argument="dict"` passes the
parameters by name. A point is feasible when every violation is at most `tol` (default 1e-3); an impossible problem is
reported as `feasible=False`, never hidden.

## Reference problem

`examples/physics_optimizer/01_constrained_shape_six_methods.py`: the torsional rigidity (integral of `u` for
`-laplace(u) = 1`, `u = 0` on the boundary) of an `a x b` rectangle from the differentiable finite-element solver,
maximised at fixed area. The square `a = b = 1` is the known optimum. All six methods find it:

| Method | a, b | value | violation | evaluations |
|---|---|---|---|---|
| slsqp | 1, 1 | -0.0340297 | 1e-14 | 17 |
| adjoint | 1, 1 | -0.0340297 | 1e-14 | 17 |
| penalty | 1.001, 0.999 | -0.0340298 | 3e-6 | 3001 |
| augmented_lagrangian | 1, 1 | -0.0340297 | 2e-9 | 2001 |
| differential_evolution | 1, 1 | -0.0340637 | 5e-4 | 605 |
| bayesian | 0.998, 1.003 | -0.0340975 | 1e-3 | 61 |

The gradient methods are the cheapest in evaluations when gradients exist; Bayesian optimisation reaches the same answer in
61 evaluations without gradients, which is the one to use when each evaluation is an expensive simulation. Optimal control
and MPC are not part of this interface (roadmap X32); the existing `pinneapple_design.design_optimizer` pipeline is unchanged.

## Explicit sparse linear and mixed-integer models

Use a matrix model when the linear objective and constraints are known explicitly.
The callable API above does not infer linearity. For example, maximize
3x + 5y subject to x + 2y <= 6, x + y <= 4, and x, y >= 0:

```python
from scipy.sparse import csr_matrix
from pinneapple_core.optim import LinearModel, LinearVariable, LinearRow

model = LinearModel(
    variables=[
        LinearVariable("x", unit="u", id="v1"),
        LinearVariable("y", unit="u", id="v2"),
    ],
    rows=[
        LinearRow("r1", upper=6, unit="u1", id="row1"),
        LinearRow("r2", upper=4, unit="u2", id="row2"),
    ],
    matrix=csr_matrix([[1, 2], [1, 1]]),
    objective=[3, 5],
    sense="maximize",
    objective_unit="u_obj",
)
result = model.solve()
assert result.status == "optimal"
assert result.params == {"x": 2.0, "y": 2.0}
assert result.objective_value == 16.0
```

Column and row order follow their descriptor sequences; names and IDs must each
be unique in their own namespace. IDs default to names. Units are metadata and
are not automatically converted. Rows support lower, upper, ranged, and equality
bounds. Variables may declare `kind="integer"` or `kind="binary"`; binary
variables default to [0, 1]. The matrix stays sparse. SciPy's HiGHS `linprog`
and `milp` backends use the existing SciPy >= 1.10 dependency.

The reported incumbent must pass the original-unit bound/row and integrality
checks. `feasibility` contains violations keyed by IDs, while `max_violation`
is the maximum raw bound/row component (not a dimensionless comparison between
units), and `max_integrality_violation` is kept separate. `optimal`,
`time_limit`, `limit`, `infeasible`, `unbounded`,
`infeasible_or_unbounded`, `unknown`, and `error` distinguish outcomes; the
solver's raw status and message are retained. A model or numerical error is
not evidence of infeasibility. Independently feasible finite points may be
retained for ambiguous, unknown, or error outcomes, but their solver bound and
gap are withheld. A feasible time-limited incumbent is not proof of optimality.
MIP dual bounds and relative gaps use the original objective sense, and are
checked for direction, gap consistency and the requested/default optimality
gap. Bound direction uses an absolute 1e-8 and relative 1e-7 tolerance
(with scale at least 1); gap consistency uses absolute 1e-7 and relative 1e-6.
The optimality threshold uses 1e-4 by default (or the supplied MIP gap), with
the same absolute and relative gap tolerances. Contradictory evidence becomes
an error; missing required MIP optimality evidence becomes unknown. A limited
solve with zero incumbent objective and nonzero bound has no finite relative
gap to report. These are consistency
checks, not independent dual certificates. Successful LPs report their optimal
value as the bound and a zero gap, never a fabricated bound for interrupted LPs.
Sparse storage is validated before duplicate coefficients are combined.
Integer duplicates are accumulated using arbitrary-precision integers and the
final sum is converted once to float64 (not each integer separately).
Floating-point storage is copied to float64 before coalescing. Nonfinite
sums are refused. The canonical matrix and solver still use float64, so
integer sums outside its exact representable range may round once. Python
coefficient sequences containing booleans are refused before NumPy promotion; already-coerced numeric arrays
cannot reveal their original Python element types.
LP/MPS file exchange is a separate increment.
