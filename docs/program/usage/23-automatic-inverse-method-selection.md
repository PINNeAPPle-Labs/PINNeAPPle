# 23 — Automatic inverse method selection

Every estimator in `pinneapple_analysis.inverse_problems` will happily return a number for a parameter the data cannot
see, and that number gets quoted. `selection.select` assesses identifiability *before* choosing a method and refuses
the problem instead of solving it; when the problem is solvable it returns the method plus the sentence that chose it
and the identifiability report attached. `solve_auto` is `select` followed by `solve_inverse`, raising `Unidentifiable`
rather than returning a value nobody should quote. Reachable as `pp.inverse`. Reach for it instead of picking a
method by name — the refusal is the reason the module exists.

## The method, the reason, and the refusal

```python
import numpy as np

from pinneapple_analysis.inverse_problems.forward import Observations, Parameter
from pinneapple_analysis.inverse_problems.selection import Unidentifiable, build, select, solve_auto

def observations(values=(2.0, 4.0, 6.0)):
    return Observations({"x": np.array([1.0, 2.0, 3.0])}, 0.01, observable=np.array(["y"] * 3),
                        values=np.array(values))

identified = build(lambda theta, inputs: theta["k"] * inputs["x"], observations(),
                   [Parameter("k", 1.0, 0.1, 10.0)], name="linear")
selection = select(identified)
print(selection.method, "|", selection.rationale)
print("identifiability rank", selection.identifiability.rank, "of", selection.identifiability.n_parameters)
print("k =", solve_auto(identified)["theta"]["k"])

confounded = build(lambda theta, inputs: theta["a"] * theta["b"] * inputs["x"], observations(),
                   [Parameter("a", 1.0, 0.1, 10.0), Parameter("b", 1.0, 0.1, 10.0)])
print(select(confounded).describe()[:100])
try:
    solve_auto(confounded)
except Unidentifiable as refusal:
    print("raised:", refusal.selection.reason[:75])

underdetermined = build(
    lambda theta, inputs: theta["a"] * inputs["x"] + theta["b"] * inputs["x"] ** 2 + theta["c"],
    Observations({"x": np.array([1.0, 2.0])}, 0.01, observable=np.array(["y"] * 2),
                 values=np.array([2.0, 4.0])),
    [Parameter("a", 1.0, 0.1, 10.0), Parameter("b", 1.0, 0.1, 10.0), Parameter("c", 0.5, 0.1, 10.0)])
print(select(underdetermined).refused, "| with the prior allowed:", select(underdetermined,
                                                                          allow_regularised=True).method)
```

**What to expect.** `least_squares | 1 unknown(s) against 3 measurement(s) on a cheap model: least squares uses the
structure the problem has, with a finite-difference Jacobian`, then `identifiability rank 1 of 1`, then the recovered
`k = 2.0`. The confounded problem `a * b * x` is refused and the reason names the parameters and the rank:
`refused: a, b cannot be determined from these measurements (rank 1 of 2); no method will produce a v…`,
and `solve_auto` raises with the same sentence. The last line is the other boundary: `True | with the prior allowed:
bayesian` — three unknowns against two measurements are refused by default, because the answer would be the prior's
rather than the measurement's, and `allow_regularised=True` runs the Bayesian method and says so in the rationale.

## Where it lives

- `pinneapple_analysis/inverse_problems/selection.py` — `select`, `solve_auto`, `Selection` (`method`, `rationale`,
  `refused`, `reason`, `identifiability`, `describe`), `Unidentifiable`.
- `pinneapple_analysis/inverse_problems/identifiability.py` — `analyze_identifiability`: structural rank, profile
  and posterior off, which is what `select` runs first.
- `pinneapple_analysis/inverse_problems/studio.py` — `solve_inverse`, the estimator `solve_auto` calls with the chosen
  method and the identifiability report.
- `scripts/identifiability_recovery.py` — the same check as a script.
- Tests: `tests/test_inverse_selection.py` — `::test_an_unidentifiable_problem_is_refused_and_the_reason_names_the_parameters`,
  `::test_solve_auto_raises_rather_than_returning_a_number_for_an_unidentifiable_problem`,
  `::test_more_unknowns_than_measurements_is_refused_by_default`,
  `::test_the_regularised_route_is_available_when_the_caller_asks_for_it`.
