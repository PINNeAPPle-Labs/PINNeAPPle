# 22 — Unified inverse API

`pinneapple_analysis.inverse_problems.studio` already has the front door — `InverseProblem`, `solve_inverse`,
`compare_methods`, `available_methods` — but it wants a `ForwardModel`, and what a caller actually has is a solver
result, a trained surrogate, a PINN, a saved model file, or a function written in a notebook.
`pinneapple_analysis.inverse_problems.selection` adapts all five (`forward`, detecting the kind by capability rather
than by type), assembles the problem from the observations (`build`), and names which of the five explicit inputs is
missing (`check`). Reachable as `pp.inverse`. Reach for it when you have data and a model and want to know what it
costs to state the inverse problem properly before any estimator runs.

## Five things you might have, one thing the solver takes

```python
import tempfile
from pathlib import Path

import numpy as np
import torch

from pinneapple_analysis.inverse_problems.forward import Observations, Parameter
from pinneapple_analysis.inverse_problems.selection import KINDS, build, check, forward

observations = Observations({"x": np.array([1.0, 2.0, 3.0])}, 0.01,
                            observable=np.array(["y"] * 3), values=np.array([2.0, 4.0, 6.0]))

def k_times_x(theta, columns):
    return theta["k"] * columns["x"]

class SolverResult:
    def predict_fn(self, matrix, **theta):
        return matrix[:, 0] * theta["k"]

class TrainedSurrogate:
    def predict(self, matrix, **theta):
        return matrix[:, 0] * theta["k"]

folder = Path(tempfile.mkdtemp())
dense = torch.nn.Linear(1, 1, bias=False)
with torch.no_grad():
    dense.weight.fill_(2.0)
torch.jit.trace(dense, torch.zeros(3, 1)).save(str(folder / "model.ptc"))

for label, source in (("function", k_times_x), ("solution", SolverResult()),
                      ("surrogate", TrainedSurrogate()), ("file", folder / "model.ptc")):
    print(f"{label:<10} -> {type(forward(source, name=label)).__name__}")
print(sorted(KINDS))

problem = build(k_times_x, observations, [Parameter("k", 1.0, 0.1, 10.0)], name="linear")
print(problem.model.inputs, problem.model.outputs, check(problem))

problem.observations.sigma = np.array([0.01, 0.0, 0.01])
print(check(problem))
```

**What to expect.** Four sources and one destination:
`function -> CallableModel`, `solution -> CallableModel`, `surrogate -> CallableModel`, `file -> CallableModel`, and
`['file', 'forward_model', 'function', 'solution', 'surrogate']` for the five kinds the module documents. A plain
`ForwardModel` is passed through unchanged; something with no `predict_fn`, no `predict` and no `__call__` is refused
rather than guessed at. Then `['x'] ['y'] []` — `build` fills the columns and observables from the observations, which
is where they are actually known, and a well-stated problem passes the check. Then the check's finding once a sigma is
zeroed: `['every measurement needs a positive, finite sigma; 1 do not have one']`. The five explicit inputs are
observations, unknowns, priors, bounds and measurement uncertainty; a problem that leaves one defaulted is reported
rather than run with a silent assumption.

## Where it lives

- `pinneapple_analysis/inverse_problems/selection.py` — `KINDS`, `forward`, `build`, `check`, `select`, `solve_auto`,
  `Selection`, `Unidentifiable`.
- `pinneapple_analysis/inverse_problems/forward.py` — `ForwardModel`, `CallableModel`, `Observations`, `Parameter`,
  `ParameterSet`.
- `pinneapple_analysis/inverse_problems/studio.py` — the existing front door: `InverseProblem`, `solve_inverse`,
  `compare_methods`, `available_methods`. The module above adapts into it and does not replace it.
- `pinneapple_analysis/inverse_problems/identifiability.py` — `analyze_identifiability`, used by `select`.
- Tests: `tests/test_inverse_selection.py` (including `::test_the_package_already_had_a_front_door_and_this_module_does_not_replace_it`).
