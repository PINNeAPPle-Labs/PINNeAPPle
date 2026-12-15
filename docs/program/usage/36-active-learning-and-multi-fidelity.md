# 36 — Active learning and multi-fidelity

`pinneapple_data.adaptive_sampling` decides where the next evaluation is worth spending: four acquisitions by name
(`uncertainty`, `error`, `residual`, `diversity`), a budget, and a stopping rule measured on the surrogate's own
uncertainty. The held-out set is passed in and removed from every pool, so the loop cannot spend an evaluation on the
data it will later be measured against. Reach for it when each evaluation costs a solver run and you have more designs
than budget.

## Template

```python
import numpy as np

from pinneapple_data.adaptive_sampling import ACQUISITIONS, REQUIRES, Stopping, adapt

SPACE = {"a": (0.0, 1.0), "b": (0.0, 1.0)}
held_out = np.array([[0.5, 0.5], [0.25, 0.75], [0.75, 0.25]])
seen = []


def response(X):                                   # the expensive thing: an analytic stand-in here
    X = np.atleast_2d(np.asarray(X, float))
    return np.sin(3.0 * X[:, 0]) * np.exp(-X[:, 1])


def counted(X):
    seen.append(np.atleast_2d(np.asarray(X, float)))
    return response(X)


design = adapt(counted, SPACE, budget=64, n_initial=8, batch=4, signals=("uncertainty",), seed=1,
               stopping=Stopping(patience=1, min_gain=0.5), protect=held_out)
print(ACQUISITIONS)
print(REQUIRES["residual"])
print(design.n_evals, design.signals, len(design.rounds), design.stop["reason"])
evaluated = np.vstack(seen)
print("evaluated held-out:", any(np.all(np.isclose(evaluated, point), axis=1).any() for point in held_out))

try:
    adapt(counted, SPACE, budget=16, n_initial=6, batch=5, signals=("residual",), seed=0)
except ValueError as exc:
    print("refused:", exc)
```

**What to expect.** The four names, then what `residual` needs before it can score anything: `a residual callable,
passed as signals={'residual': fn}`. `20 ['uncertainty'] 4 no_gain` reads as: twenty evaluations spent of the
sixty-four allowed, one signal, four rounds, and the loop stopped on the rule rather than on the budget — the rule
watches the surrogate's mean predictive standard deviation over the pool, and `design.stop` keeps the round it stopped
on, the value and the limit it was compared with (`reason='budget'` with `stop is False` when the budget is what
ended it). `evaluated held-out: False` is the property the phase is about: none of the three protected points was ever
handed to the evaluator. The last line is the refusal that keeps the acquisition honest: `the 'residual' acquisition
needs a residual callable: theirs is the only one that knows the equation, so pass signals=[{'residual': fn}]
(see REQUIRES)`.

`error` measures the surrogate's residual where the data is and carries it to the pool by the nearest labelled point —
a stated assumption, not a measured error; `'uncertainty'` and `'diversity'` read the model and the evaluated points.
Multi-fidelity scheduling (which fidelity to spend on) is not part of this loop: it picks *where*, not *at what
fidelity*.

## Where it lives

- `pinneapple_data/adaptive_sampling.py` — `ACQUISITIONS`, `REQUIRES`, `Stopping`, `adapt`, the design record
  (`X`, `y`, `rounds`, `signals`, `stop`, `stopping`, `report()`), `protect=` for the held-out set.
- Tests: `tests/test_active_learning.py` (33) — budget spent exactly, stopping before the budget, the four
  acquisitions disagreeing about where to look, and `test_the_held_out_set_is_never_evaluated`.
- Related: `pinneapple_analysis` carries the multi-fidelity side and `pinneapple_autolab.choose_next` the
  cost-aware acquisition.
