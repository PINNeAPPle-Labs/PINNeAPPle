# Abstract Ornstein-Uhlenbeck trajectory forecast

The legacy preset and generator remain unchanged. This companion uses the same dimensionless exact Gaussian transition, stationary initial law, dt, theta, sigma, observation-noise level, target and horizons. Observation noise uses training-only scale instead of legacy per-trajectory standard deviation. The seed and 20 disjoint groups (12/4/4) are frozen before training. No applied interpretation.

```
python -m examples.near_random_forecasting.ou_reference --out results/ou_disjoint --generate-only
python -m examples.near_random_forecasting.ou_reference --out results/ou_disjoint --fit-existing
```

Independent exact conditional mean uses known generative law and finite causal history; covariance-matrix computation independently checks it. This is an oracle comparator, explicitly not a trained empirical baseline. Train-only mean and ridge plus persistence provide ordinary comparators. Brownian coupling conserves shared increments and generates the exact jointly Gaussian OU stochastic integral, rather than comparing independent random samples; Euler refinement measured against exact transition. Independent seeded sample first/second moments checked. Fixed 80 epochs, 32-sample history, six horizons, dev-only empirical interval radius. Dependence of overlapping windows and only four calibration paths prevents formal exchangeable conformal claims. External-model VeriPhysics callable contract only, no physical validation. Model, actual mathematical trajectories, predictions, origins, plot, hashes and measured report retained. No artificial geometry.
