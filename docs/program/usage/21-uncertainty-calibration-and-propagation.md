# 21 — Uncertainty calibration and propagation

Two numbers decide whether an interval may be quoted: the coverage it actually delivers and the width it had to grow
to deliver it. Reported apart, either one can be made to look good — coverage by widening, width by claiming more
certainty than the model has. `pinneapple_analysis.uncertainty.calibration_report` prints them together and admits a
level only when it lies inside the exact two-sided binomial interval of the observed coverage; `gum.py` is the
arithmetic half, the GUM budget with a coverage factor chosen by degrees of freedom. Reach for the first before
quoting a prediction interval, and for the second when the uncertainty has sources rather than a variance.

## The budget: uc, k and U

```python
from pinneapple_analysis.uncertainty.gum import Contribution, budget, combined, coverage_factor

components = [Contribution("resolution", 0.5), Contribution("calibration", 1.2, dof=4),
              Contribution("repeatability", 0.05, sensitivity=10.0, dof=9)]
table = budget(components, confidence=0.95, dof=9)
print(f"uc {table['uc']:.6f}  k {table['k']:.6f}  U {table['U']:.6f} at {table['confidence']:.0%}")
for row in table["components"]:
    print(f"  {row['source']:<14} u {row['standard']:<6} c {row['sensitivity']:<5} "
          f"c*u {row['weighted']:.4f}  {row['share']:.1%}")

print(coverage_factor(0.95), coverage_factor(0.95, dof=9))
try:
    combined(components, correlated=True)
except ValueError as refusal:
    print("refused:", str(refusal)[:70])
```

**What to expect.** `uc 1.392839  k 2.262157  U 3.150820 at 95%` — `u_c` is the root sum of squares of the
sensitivity-weighted components, and `k` is Student's t at 9 degrees of freedom, not 1.96. Then the budget rows sorted
by share, with `calibration` at 74.2 % and the other two at 12.9 % each. The last two lines show the difference the
degrees of freedom make: `1.9599639845 2.2621571627982027`. `combined(..., correlated=True)` raises rather than
dropping the covariance terms — `a correlated budget needs the covariance terms, which this function does not take` — because a
`u_c` computed without them is smaller than the truth, which is the wrong direction for an uncertainty to be wrong in.

## Coverage and width, together

```python
import numpy as np

from pinneapple_analysis.uncertainty.calibration_report import compare, report

rng = np.random.default_rng(0)
mean = rng.normal(size=2000)
truth = mean + rng.normal(size=2000)
honest = report(mean, truth, np.ones_like(mean))            # the width the data actually has
overconfident = report(mean, truth, np.full_like(mean, 0.5))  # half of it
print("calibrated:", honest.calibrated, overconfident.calibrated)
for row in honest.levels:
    print(" ", row.describe())

difference = compare(overconfident, honest)
print("improved", difference["improved"], "| width grew", difference["width_grew"],
      "| ratios", [round(row["width_ratio"], 2) for row in difference["rows"]])
```

**What to expect.** `calibrated: True False` — coverage alone would have called both of them calibrated at 50 %,
because a narrow interval still contains the median. Then one line per level, each with the binomial interval and the
verdict: `95%: coverage 0.950 (interval 0.941–0.957), mean width 3.92 — admitted`. Then
`improved True | width grew True | ratios [2.0, 2.0, 2.0, 2.0]`: the recalibration doubled the width at every level,
and `compare` reports that as the price rather than as a success. `CalibrationReport.calibrated` requires every level
admitted **and** the calibration error small; coverage by inflation does not clear both.

## Where it lives

- `pinneapple_analysis/uncertainty/gum.py` — `Contribution`, `combined`, `coverage_factor`, `expanded`, `budget`;
  normal `k` from the library's own table, Student-t from the regularized incomplete beta.
- `pinneapple_analysis/uncertainty/calibration_report.py` — `LEVELS`, `LevelReport`, `CalibrationReport`, `report`,
  `compare`.
- `pinneapple_analysis/uncertainty/interval_admission.py` — `coverage_lower_bound`, the binomial admission rule.
- `pinneapple_analysis/uncertainty/recalibration.py` — `VarianceScaling`, `TemperatureScaling`; the scaling that
  reaches any coverage by inflating, which is why `compare` prints the width.
- Tests: `tests/test_uncertainty_budget.py` (29 tests, including `k` against the published table and a bisection
  reference for the t quantile), `tests/test_calibration_report.py`.
