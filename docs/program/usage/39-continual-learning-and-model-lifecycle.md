# 39 — Continual learning and model lifecycle

Two questions, one module (`pinneapple_core.model_lifecycle`): has the model lost something it used to know, and has a
replacement earned the approval it is asking for. The first is arithmetic on the evaluation matrix — accuracy,
forgetting and backward transfer, with unmeasured cells skipped rather than read as zero. The second is a policy about
evidence: a candidate brings its own validation, dated newer than the approval it would replace, on every trusted task,
with each metric improving in its declared direction.

## Template

```python
import numpy as np

from pinneapple_core.model_card import ModelCard
from pinneapple_core.model_lifecycle import Version, continual, forgot, replacement

# R[i][j]: the score on task j after training through task i; NaN is a task nobody evaluated
matrix = np.array([[0.90, np.nan, np.nan],
                   [0.80, 0.70, np.nan],
                   [0.60, 0.75, 0.50]])
report = continual(matrix)
print({key: report[key] for key in ("accuracy", "forgetting", "backward_transfer", "n_evaluated")})
print("lost:", forgot(matrix))

approved = Version(name="surrogate-v1",
                   card=ModelCard(validation={"decision": "APPROVED", "at": "2026-01-01T00:00:00+00:00"}),
                   metrics={"rmse": 0.10, "r2": 0.90}, senses={"rmse": "min", "r2": "max"})
better = Version(name="surrogate-v2",
                 card=ModelCard(validation={"decision": "APPROVED", "at": "2026-02-01T00:00:00+00:00"}),
                 metrics={"rmse": 0.08, "r2": 0.93})
print("promote:", replacement(approved, better))

worse = Version(name="surrogate-v3",
                card=ModelCard(validation={"decision": "APPROVED", "at": "2026-03-01T00:00:00+00:00"}),
                metrics={"rmse": 0.12})
print("refused:", replacement(approved, worse))
```

**What to expect.** `{'accuracy': 0.6166…, 'forgetting': 0.125, 'backward_transfer': -0.125, 'n_evaluated': 6}` — the
three measures are the arithmetic of the file: task 0 went 0.9 → 0.6, task 1 gained 0.05, and the mean of the signed
losses is 0.125. `lost: [0]` names the task that lost, worst first; a one-point wobble stops counting as a loss when
the caller passes a `tolerance`. The two `NaN` cells are counted as *not evaluated*, never as zeros — reading a blank
as zero would report a catastrophic forgetting that never happened.

`promote: []` — an empty list is the approval: the candidate's evidence is newer, covers the trusted tasks and both
metrics improve in their declared direction. `refused:` prints every reason at once, not the first:
`['rmse rose from 0.1 to 0.12, more than the 0 the caller allowed', 'surrogate-v3 reports no r2, and surrogate-v1 is
trusted at 0.9']`. `require_replacement` raises `ReplacementRefused` carrying the same list; a metric with no declared
direction is refused rather than assumed, because "0.08 is better than 0.10" is true for an RMSE and false for an R².

Drift — accuracy loss, miscalibration, input shift, residual trend against thresholds — is measured separately by
`pinneapple_analysis.uncertainty.drift.assess_drift` (`pp.assess_drift`); this phase adds the forgetting half and the
promotion policy, and does not retune those thresholds.

## Where it lives

- `pinneapple_core/model_lifecycle.py` — `Version`, `continual`, `forgot`, `replacement`, `require_replacement`,
  `MEASURES`, `ReplacementRefused`, `LifecycleError`.
- `pinneapple_core/model_card.py` — `ModelCard` and its `validation` block (decision, date, tasks), which is what the
  policy reads.
- `pinneapple_analysis/uncertainty/drift/` — `assess_drift`, `DriftThresholds`.
- Tests: `tests/test_model_lifecycle.py` (21), `tests/test_twin_lifecycle.py`.
