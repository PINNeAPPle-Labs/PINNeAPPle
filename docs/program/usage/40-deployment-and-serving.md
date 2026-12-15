# 40 — Deployment and serving

Two halves that are not the same step. `pp.deploy.export_onnx` / `export_torchscript` (`pinneapple_tools.model_export`)
take a validated model out of the library as a file something else can serve. The boundary in
`pinneapple_tools.serving` takes a *request*: it checks the fields, their units and their declared ranges, then the
applicability envelope, and returns one of four outcomes — `answered`, `fallback` to the physical solver,
`abstained`, `rejected`. A bad request is rejected; a hard question is abstained from; the two are never collapsed into
one error.

## Template

```python
import json
import tempfile
from pathlib import Path

import numpy as np

import pinneapple as pp
from pinneapple_analysis.uncertainty.applicability import ApplicabilityDomain
from pinneapple_analysis.uncertainty.prediction import GuardedPredictor


class PullHead:
    """y = 2 x with a proportional deviation: small enough that the answers are checkable by hand."""

    level, name = 0.9, "bar-pull"

    def mean_std(self, X):
        x = np.asarray(X, float)[:, 0]
        return 2.0 * x, 0.05 * np.abs(x) + 0.01


def solver(X):
    """The high-fidelity answer the model falls back to: the same 2 x, at the cost of a run."""
    return 2.0 * np.asarray(X, float)[:, 0]


folder = Path(tempfile.mkdtemp())
trail = folder / "audit.jsonl"
domain = ApplicabilityDomain.fit(np.linspace(1.0, 10.0, 40).reshape(-1, 1), names=["length"])
boundary = pp.deploy.ServingBoundary(
    GuardedPredictor(PullHead(), domain, solver=solver, audit_path=str(trail)),
    pp.deploy.InputSchema((pp.deploy.Field("length", "m", low=0.1, high=10.0),), name="bar"),
    output_unit="N", name="bar-pull")

for answer in boundary.predict_many([{"length": 2.0}, {"length": 0.5}, {"length": 20.0},
                                     {"length": {"value": 2000.0, "unit": "mm"}}]):
    print(answer.outcome, answer.source, None if answer.value is None else round(answer.value, 3), answer.problems)

print(json.loads(trail.read_text().splitlines()[0])["action"])

without_solver = pp.deploy.ServingBoundary(
    GuardedPredictor(PullHead(), domain),
    pp.deploy.InputSchema((pp.deploy.Field("length", "m", low=0.1, high=10.0),), name="bar"), output_unit="N")
outside = without_solver.predict({"length": 0.5})            # inside the schema, outside the fitted envelope
print(outside.outcome, round(outside.distance, 4), outside.value)
```

**What to expect.** One line per request: `answered model 4.0 []`, `fallback solver 1.0 []`, then two refusals that
never reached the model — `rejected None ['\'length\' is 20 (m) and the model accepts [0.1, 10] m']` and
`rejected None ['\'length\' is given in \'mm\' and the model takes \'m\': convert it before sending, this boundary does
not guess a conversion']`. A wrong unit is refused, never converted quietly. The audit trail carries one line per
fallback and per refusal, naming the case and the action (`solver`, for the fallback above). Then the fourth outcome,
with no solver attached: `abstained 0.5342 None` — the request is a good request, the model simply has no business
answering it, so it carries no number (the `distance` says how far outside it is, and the `reason` names the case). An
abstention cannot carry a number — `Answer(outcome="abstained", value=1.0)` raises — so "I do not know" has no
number-shaped rendering.

## Exporting the file

```python
import tempfile
from pathlib import Path

import torch

import pinneapple as pp

folder = Path(tempfile.mkdtemp())
head = torch.nn.Sequential(torch.nn.Linear(2, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1))
onnx = Path(pp.deploy.export_onnx(head, str(folder / "head.onnx"), torch.zeros(1, 2)))
scripted = Path(pp.deploy.export_torchscript(head, str(folder / "head.pt"), torch.zeros(1, 2)))
print(onnx.suffix, onnx.stat().st_size > 0, scripted.suffix, scripted.stat().st_size > 0)
print(pp.deploy.OUTCOMES)
```

**What to expect.** `.onnx True .pt True` — two files a serving stack can load without this package — and the four
outcomes the boundary can return: `('answered', 'fallback', 'abstained', 'rejected')`. `pp.deploy` deliberately does not
claim a serving stack: the HTTP layer lives in the Studio API (a separate repository), and `pp.validate` is the step
before this one, not an optional one.

## Where it lives

- `pinneapple_tools/serving.py` — `Field`, `InputSchema.validate`/`vector`, `ServingBoundary.predict`/`predict_many`/
  `describe`, `Answer`, `OUTCOMES`.
- `pinneapple_analysis/uncertainty/prediction.py` (`GuardedPredictor`) and
  `pinneapple_analysis/uncertainty/applicability.py` (`ApplicabilityDomain.fit`) — the envelope that decides
  `fallback`/`abstained`.
- `pinneapple_tools/model_export/` — `export_onnx`, `export_torchscript`; `pinneapple/deploy.py` — the namespace.
- Tests: `tests/test_serving_boundary.py` (22), `tests/test_namespace_facades.py`
  (`test_the_exporters_are_the_model_export_ones`).
