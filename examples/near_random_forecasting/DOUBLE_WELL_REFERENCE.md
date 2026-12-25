# Dimensionless double-well forecasting: disjoint trajectories

The existing `forecast_lab.case("double_well")` and synthetic generator are unchanged. The new companion study uses the same scalar mathematical drift, additive Brownian convention, default coefficients, starting value, sample interval and legacy horizons. It uses 200 substeps and independent observation random streams. Unlike the legacy whole-trajectory relative observation noise, the 0.1 relative scale is computed solely on training trajectories, then frozen. This is a deliberately distinct protocol, not a re-score of the legacy study.

Run:
```
python -m examples.near_random_forecasting.double_well_reference --out results/double_well_disjoint --generate-only
python -m examples.near_random_forecasting.double_well_reference --out results/double_well_disjoint --fit-existing
```

The numerical study compares shared Brownian increments with a finer reference, plus an independent exact deterministic solution. The 20 independent trajectories are frozen in groups 12/4/4; each causal 32-sample history predicts eight future horizons, with no trajectory overlap across partitions. Fit is fixed at 80 epochs; ridge and persistence are comparators, scaler and ridge use train only. Validation absolute residual quantiles define empirical intervals; overlapping windows and only four independent calibration groups do not justify treating the intervals as conformal guarantees. The locked group is not used to choose settings. Native state/observations, origins, predictions, per-horizon RMSE and coverage, checkpoint and plot are saved. External-model VeriPhysics checks only the callable contract; missing equation/measurement checks are not passed. No physical validation or applied interpretation is claimed.


## Measured fixed campaign (CPU, seed 10817)

- 20 trajectories, 512 samples each, 12/4/4 groups; 2,124/708/708 windows. No observations shared across groups.
- Deterministic RMSE at 25/50/100/200 substeps: 9.460e-5 / 4.729e-5 / 2.364e-5 / 1.182e-5. First-order temporal convergence.
- Eight independent shared-increment trials, versus 400-substep numerical reference: RMSE 0.0037313 / 0.0017180 / 0.00070073 / 0.00028583. Fine reference is numerical, not exact stochastic solution.
- 6,792-parameter MLP, fixed 80 epochs, 0.3974 s measured CPU fitting. Locked RMSE beat persistence at all 8 horizons but not ridge at horizons 32, 64 and 128. At horizon 128: model 1.0551, ridge 0.9752, persistence 1.3222. Empirical locked coverage across horizons 86.86–95.76%, with only four independent calibration paths.
- External-model VeriPhysics callable checks: 6 PASS, 4 NOT RUN; coverage 0.6; no physical equation/test validation.
- **Research model REJECT**: locked comparison to ridge failed at three horizons. No selection or retuning on locked results.
- Checkpoint SHA256: `54748cc5e5582330126e9c99a91fb8890c89a50ddd11f57558726a1359219e5b`.
- Data SHA256: `1545817524a11489270a12702d302aa46683461eb204cf3f6afa17031be82331`.
- Eight targeted tests passed; Ruff clean on the three new Python files.
