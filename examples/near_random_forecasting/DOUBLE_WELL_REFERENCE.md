# Dimensionless double-well forecasting: disjoint trajectories

The existing `forecast_lab.case("double_well")` and synthetic generator are unchanged. The new companion study uses the same scalar mathematical drift, additive Brownian convention, default coefficients, starting value, sample interval and legacy horizons. It uses 200 substeps and independent observation random streams. Unlike the legacy whole-trajectory relative observation noise, the 0.1 relative scale is computed solely on training trajectories, then frozen. This is a deliberately distinct protocol, not a re-score of the legacy study.

Run:
```
python -m examples.near_random_forecasting.double_well_reference --out results/double_well_disjoint --generate-only
python -m examples.near_random_forecasting.double_well_reference --out results/double_well_disjoint --fit-existing
```

The numerical study compares shared Brownian increments with a finer reference, plus an independent exact deterministic solution. The 20 independent trajectories are frozen in groups 12/4/4; each causal 32-sample history predicts eight future horizons, with no trajectory overlap across partitions. Fit is fixed at 80 epochs; ridge and persistence are comparators, scaler and ridge use train only. Validation absolute residual quantiles define empirical intervals; overlapping windows and only four independent calibration groups do not justify treating the intervals as conformal guarantees. The locked group is not used to choose settings. Native state/observations, origins, predictions, per-horizon RMSE and coverage, checkpoint and plot are saved. External-model VeriPhysics checks only the callable contract; missing equation/measurement checks are not passed. No physical validation or applied interpretation is claimed.
