# RBF and Kriging surrogates

```python
import numpy as np
from pinneapple_data.approximation import OrdinaryKriging, RBFSurrogate

x = np.random.default_rng(0).uniform(-1, 1, (30, 2))  # (n, d)
y = np.sin(2 * x[:, 0]) + x[:, 1] ** 2                # (n,)

model = OrdinaryKriging(x, y)          # or RBFSurrogate(x, y)
pred = model.predict(x[:5])            # (5,)
scores = model.outlier_scores()        # (n,), higher is more suspect
errors, std = model.loo_errors()       # Kriging; RBF returns errors only
```

## Scores
- Kriging: absolute LOO error divided by its predictive standard deviation.
- RBF: absolute LOO error divided by the median absolute LOO error.
- Use them to rank samples. They are not probabilities, have no fixed threshold and are not comparable between models.

## Limitations
- Kriging LOO keeps the hyperparameters fitted on all data: a diagnostic, not fully refitted cross-validation.
- Tests cover one corrupted central sample, not boundary points or several outliers.
- RBF LOO refits once per sample, so it is slow for large designs.

## Branin check
`python benchmarks/kriging_branin_loo.py` (needs `smt`) compares Kriging LOO residuals with SMT KRG 2.15.1
(constant trend, squared-exponential kernel, matched length scale and nugget). Normalized RMSE divides by the
standard deviation of the clean response at all n design points. This checks agreement between implementations,
not against a published error range.
