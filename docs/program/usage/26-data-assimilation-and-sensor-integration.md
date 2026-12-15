# 26 — Data assimilation and sensor integration

A filter you can check, and a sensor stream whose every value says where it came from. Two questions are settled
here and neither is settled by running the code: *is the estimate right* — answered against the exact
linear-Gaussian posterior rather than against the filter itself — and *is this number a measurement* — answered by
labelling every instant `observed`, `filled` or `gap` instead of filling holes with zeros. The estimator is
`pinneapple_analysis.state_estimation`; the ingestion half is reached through `pp.dt`
(`pinneapple_systems.digital_twin.ingest`).

## Template

```python
import numpy as np

from pinneapple_analysis.state_estimation import (
    LinearGaussian,
    compare,
    filter_trajectory,
    require_agreement,
    trajectory,
)
from pinneapple_analysis.state_estimation.reference import ReferenceDisagreement

F = np.array([[1.0, 0.1], [0.0, 1.0]])          # a constant-velocity state
H = np.array([[1.0, 0.0]])                      # position is measured
Q, R = np.diag([1e-4, 1e-4]), np.array([[1e-2]])

rng = np.random.default_rng(7)
state, observations = np.array([0.0, 1.0]), []
for _ in range(12):
    state = F @ state + rng.normal(0.0, 0.01, 2)
    observations.append(H @ state + rng.normal(0.0, 0.1, 1))
observations = np.array(observations)
observations[3] = np.nan                         # two instants with no measurement at all
observations[4] = np.nan

model = LinearGaussian(F=F, H=H, Q=Q, R=R)
exact = trajectory(model, observations, x0=[0.0, 0.0], P0=np.eye(2))     # one linear solve, no gain
result = compare(filter_trajectory(model, observations, x0=[0.0, 0.0], P0=np.eye(2)), exact)
print(exact.n_observed, exact.n_missing, result.passed, f"{result.max_state_error:.1e}", f"{result.max_cov_error:.1e}")

wrong = LinearGaussian(F=F, H=H, Q=100.0 * Q, R=R)      # a filter with the wrong process noise
caught = compare(filter_trajectory(wrong, observations, x0=[0.0, 0.0], P0=np.eye(2)), exact)
print(caught.passed, f"{caught.max_cov_error:.3f}")
try:
    require_agreement(caught)
except ReferenceDisagreement as refused:
    print(str(refused).split(":")[0])
```

**What to expect.** `10 2 True 1.6e-13 9.3e-14` — ten measured instants, two predictions, and agreement with the
exact posterior at round-off, so the two sides solved the same problem. The comparison has teeth:
`False 0.201` and a `ReferenceDisagreement` whose first line is `filter DISAGREES with the exact posterior over 12
steps`, with the state error, the covariance error and the tolerance after it. A gap is not an observation on
either side: the reference omits it and the filter predicts without updating.

Ingestion labels provenance instead of inventing values, and drift is fitted only on instants measured on both
sides:

```python
import numpy as np

import pinneapple as pp

grid = pp.dt.Grid(0.0, 1.0, 8)                                  # eight 1 s steps, t = 0..7
truth = np.linspace(20.0, 24.0, 8)
readings = [(t, float(v) + 0.5 + 0.1 * t) for t, v in zip(grid.times, truth)]
readings[2] = (readings[2][0], None)                            # a datapoint that arrived empty

aligned = pp.dt.align(readings, grid, method="linear")
print(list(map(str, aligned.source)))
print({key: aligned.report[key] for key in ("n_observed", "n_filled", "n_missing_value")})

reference = pp.dt.align([(t, float(v)) for t, v in zip(grid.times, truth)], grid)
drift = pp.dt.detect_drift(aligned, reference)
print(drift.kind, round(drift.offset, 3), round(drift.rate, 3), drift.n, f"{drift.residual_rmse:.1e}")
corrected = pp.dt.correct_drift(aligned, drift)
print(f"{float(np.nanmax(np.abs(corrected.values - truth))):.1e}", list(map(str, corrected.source)))
print(pp.dt.summarise(corrected)[:70])
print({name: capability.state for name, capability in pp.dt.capabilities().items()})
```

**What to expect.** `['observed', 'observed', 'filled', 'observed', ...]` — the empty reading is `filled` by
interpolation and never becomes an `observed`; the report says `{'n_observed': 7, 'n_filled': 1,
'n_missing_value': 1}`. The drift is `affine 0.871 0.1 7 9.5e-16`: offset 0.871 about the mean measured instant,
rate 0.1 per second, fitted on the 7 measured instants only, with the residual at round-off. Correcting it puts
the signal back on the reference (`3.6e-15`) and leaves the provenance labels alone. The protocols are probed, not
claimed: `{'mqtt': 'ready', 'opcua': 'dependency_missing', 'modbus': 'dependency_missing', 'kafka':
'dependency_missing', 'http': 'ready', 'file': 'ready'}` on this machine — the three missing ones are client
libraries that are absent, not classes that are absent.

## Where it lives

- `pinneapple_analysis/state_estimation/reference.py` — `LinearGaussian`, `trajectory` (filter and smoother
  modes), `compare`, `require_agreement`, `ReferenceDisagreement`.
- `pinneapple_analysis/state_estimation/` — `ExtendedKalmanFilter`, `UnscentedKalmanFilter`,
  `EnsembleKalmanFilter`, `ParticleFilter` behind `filter_trajectory(method=...)`, and `StateEstimator` for the
  online case.
- `pinneapple_systems/digital_twin/ingest.py` — `Grid`, `Reading`, `align`, `detect_drift`, `correct_drift`,
  `ingest`, `capabilities`, `summarise`.
- `pinneapple_systems/digital_twin/io/stream.py` — MQTT, OPC-UA, Modbus, Kafka, HTTP and file-watch streams;
  `capabilities()` reports each as `ready`, `dependency_missing` or `not_implemented`.
- Tests: `tests/test_state_estimation_reference.py`, `tests/test_telemetry_ingest.py` (27 tests, including the
  end-to-end MQTT broker).
