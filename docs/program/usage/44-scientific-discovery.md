# 44 — Scientific discovery

Sparse regression over a library of candidate terms — SINDy for a trajectory, PDE-FIND for a field — with the two
checks that separate a discovered equation from a curve fit: it is measured on data it never saw, and every surviving
term must be able to add up to the target. `pinneapple_analysis.inverse_problems.discovery`, exposed on `pp.discover`.

## Template

```python
import numpy as np

import pinneapple as pp

t = np.linspace(0.0, 4.0, 240)
u = 3.0 * np.exp(-1.2 * t)                          # du/dt = -1.2 u, u in m, t in s
du = -1.2 * u
dim = {"m": 1, "s": -1}                             # the dimensions of the contribution each term makes

equation = pp.discover.sindy([pp.discover.Term("u", u, dim)], du, target_dimensions=dim)
print(equation.equation(), round(float(equation.coefficients[0]), 4))
print(equation.n_train, equation.n_holdout, equation.train_residual, equation.holdout_residual)
print(equation.generalises, equation.dimensionally_consistent, [term.name for term in equation.active])

wrong = pp.discover.sindy([pp.discover.Term("u", u, dim), pp.discover.Term("u^2", u ** 2, {"m": 2, "s": -1})],
                          du, target_dimensions=dim)
print(wrong.equation(), wrong.dimensionally_consistent)
print(wrong.dimension_problems[0])
```

**What to expect.** `du/dt = -1.2 u -1.2` — the equation, then the coefficient rounded to four places: recovered to
1e-2. `168 72 1.3989380648373183e-05 7.11731797357444e-07` is the chronological split (the last 30 % is held out by
default, because a random split of a trajectory puts a sample's neighbours in the training set) and the two residuals:
the equation predicts the part it never saw. `True True ['u']` is `generalises` (holdout ≤ 10 × train),
`dimensionally_consistent`, and the term that survived the threshold.

The second fit is the one worth reading: the regression keeps `u^2` with a coefficient of -4.8e-05 —
`du/dt = -1.2 u -4.795e-05 u^2 False` — and the dimensional check reports the equation as impossible anyway, because a
term whose contribution is `[m^2 s^-1]` cannot appear in an equation for `[m s^-1]`: `the term 'u^2' has dimensions
[m^2 s^-1] while the target has [m^1 s^-1]`. Declaring the dimensions per column rather than per state is what makes
the check non-vacuous; declaring none makes the report say the check was *not run*, rather than that it passed.

`pde_find` is the same regression over states plus the spatial-derivative columns the caller supplies — the derivatives
are not estimated there, because the stencil and the filter are a modelling choice that would otherwise be reported as
the equation. Both are measurements; a consistent, predictive equation can still be a coincidence, and an inconsistent
one cannot be a law.

## Where it lives

- `pinneapple_analysis/inverse_problems/discovery.py` — `Term`, `sindy`, `pde_find`, `dimensional_check`,
  `equation_string`, `DiscoveredEquation` (`train_residual`, `holdout_residual`, `generalises`,
  `dimension_problems`, `to_dict`).
- `pinneapple_analysis/inverse_problems/` — the longer workflow beside it: `CandidateLibrary`,
  `EnsembleKalmanInversion`, `DistillationConfig`, `EquationReport`, `discover_ode`/`discover_pde` (STLSQ path, AICc
  selection, bootstrap intervals, rollout check).
- `pinneapple/discover.py` — the namespace.
- Tests: `tests/test_scientific_discovery.py` (11), `tests/test_equation_discovery.py` (8),
  `tests/test_symbolic_distillation.py`.
