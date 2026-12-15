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
