# 06 — Unified Solver API

`pp.solve(problem, method)` returns a **`Solution`, and a `Solution` is a callable plus the problem it solved** —
not a dictionary of fields. That one decision is what lets `pp.compare` put a finite-element answer and an
analytic one on the same points and compute the same metric: the shared thing is `predict_fn`. On top of it sit
two contracts the phase actually adds: `pinneapple_physics.result_contract` (what every result carries, checked)
and `pinneapple_physics.execution` (a long run that can be cancelled, budgeted and checkpointed instead of lost).

## Template

```python
import numpy as np

import pinneapple as pp
from pinneapple_physics.result_contract import check, describe

problem = pp.PhysicalProblem.from_preset("burgers_1d", nu=0.01)
analytic = pp.solve(problem, "analytic")
print(pp.list_methods(), analytic.method, analytic.kind, check(analytic))
print(describe(analytic))

# a solution is a callable at the coordinates the problem declares
x = np.linspace(0.0, 1.0, 5)
print(np.round(np.asarray(analytic.predict_fn(np.column_stack([x, np.full_like(x, 0.1)]))), 6).tolist())

# two methods, one reference, one table of metrics
comparison = pp.compare(problem, ["analytic", "reference"], n_points=256)
for row in comparison.rows:
    print(row["method"], row["status"], round(row["metrics"]["relative_l2"]["u"], 6))
```

**What to expect.**

```
['analytic', 'exact', 'external', 'fem', 'pinn', 'reference'] analytic analytic {'missing': [], 'empty': []}
analytic: carries every attribute the result contract names.
[[-0.0], [-0.860124], [-0.947414], [-0.566328], [-0.0]]
analytic ok 0.022427
reference ok 0.0
```

`check` reports `missing` and `empty` separately on purpose: a solution with `info == {}` is a different violation
from one that never had the attribute. The reference is the `fdm` solver the preset names, so it scores zero
against itself — the number that matters is the analytic leg's 2.2 % and the fact that both legs are scored by the
same code. `pp.compare` never stops on a failing method: the row carries the error and the rest still run.

A long run that stops on purpose, with its work kept:

```python
from pinneapple_physics.execution import Token, run

token = Token()


def iterate(control):
    total = 0.0
    for step in range(10_000):
        control.check()                       # the whole contract with run(): one poll per iteration
        total += step
        if step % 100 == 0:
            control.save({"step": step, "total": total})
        if step == 250:
            token.cancel("enough")
    return total


outcome = run(iterate, timeout=5.0, token=token)
print(outcome.status, outcome.value, len(outcome.checkpoints), outcome.checkpoints[-1])
print(outcome.resumable, type(outcome.error).__name__, outcome.error)
```

**What to expect.**

```
cancelled None 3 {'step': 200, 'total': 20100.0}
True Cancelled enough
```

Three checkpoints survived the cancellation and the last one is what a resumed run is handed (`control.resume`).
A cancelled or timed-out run is a **result with a status**, not an exception: `run` also reports `timed_out` when
the budget is spent and `failed` when the body raises. What it deliberately does not do is interrupt a call that
never returns — a loop that does not poll is not cancellable, and `run` says so rather than leaking a thread.

## Where it lives

- `pinneapple_physics/solving.py` — `solve`, `compare`, `Solution`, `MethodNotAvailable`, the `analytic`/`exact`/
  `external`/`fem`/`pinn`/`reference` methods behind `pp.list_methods()`.
- `pinneapple_physics/result_contract.py` — `CONTRACT`, `OPTIONAL`, `check`, `satisfied`, `describe`.
- `pinneapple_physics/execution.py` — `Token`, `Control`, `Outcome`, `run`, the four statuses.
- `pinneapple/__init__.py` — `solve`, `compare`, `list_methods`, `register_method`, `Solution`.
- Tests: `tests/test_result_contract_and_namespaces.py`, `tests/test_execution_control.py`.
- The contract is *checked*, not *enforced*: no solver inherits from it, so a new method can still ship without
  it. That is the state recorded in `docs/program/status.json` (phase 06, `remaining`).
