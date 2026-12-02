# Bayesian online regime monitoring

Based on Adams and MacKay (https://arxiv.org/abs/0710.3742).
The native NumPy implementation uses a Gaussian likelihood with a
normal-inverse-gamma prior and Student-t posterior predictive.
The reset hypothesis includes the current sample in the new segment;
run lengths are one-based. Truncation discards long-run hypotheses and
renormalizes, so small max_run can bias detection.

```python
from pinneapple_veriphysics.regime_monitor import BayesianRegimeMonitor

monitor = BayesianRegimeMonitor(hazard=0.01, threshold=0.5)
for measured, predicted in [(1., 1.)]*60 + [(5., 1.)]*20:
    evidence = monitor.update_residual(measured, predicted, scale=0.1)
    if evidence.requires_revalidation:
        print("Request independent validation", evidence)
```

Calibrate hazard, prior, residual scale and threshold on representative
stable and changed regimes. A statistical alert is not a physical
violation or automatic invalidation. Predictive standard deviation is
a mixture moment, not a calibrated confidence interval. One monitor
per residual channel; multivariate and correlated observations require
a different likelihood. No automatic retraining or gate enforcement.
