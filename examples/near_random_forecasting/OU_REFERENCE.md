# Abstract Ornstein-Uhlenbeck trajectory forecast

The legacy preset and generator remain unchanged. This companion uses the same dimensionless exact Gaussian transition, stationary initial law, dt, theta, sigma, observation-noise level, target and horizons. Observation noise uses training-only scale instead of legacy per-trajectory standard deviation. The seed and 20 disjoint groups (12/4/4) are frozen before training. No applied interpretation.

```
python -m examples.near_random_forecasting.ou_reference --out results/ou_disjoint --generate-only
python -m examples.near_random_forecasting.ou_reference --out results/ou_disjoint --fit-existing
```

Independent exact conditional mean uses known generative law and finite causal history; covariance-matrix computation independently checks it. This is an oracle comparator, explicitly not a trained empirical baseline. Train-only mean and ridge plus persistence provide ordinary comparators. Brownian coupling conserves shared increments and generates the exact jointly Gaussian OU stochastic integral, rather than comparing independent random samples; Euler refinement measured against exact transition. Independent seeded sample first/second moments checked. Fixed 80 epochs, 32-sample history, six horizons, dev-only empirical interval radius. Dependence of overlapping windows and only four calibration paths prevents formal exchangeable conformal claims. External-model VeriPhysics callable contract only, no physical validation. Model, actual mathematical trajectories, predictions, origins, plot, hashes and measured report retained. No artificial geometry.


## Measured campaign

Euler RMSE against coupled exact trajectory for 1/2/4/8/16/32 steps: .0299119/.0144819/.00726304/.00351827/.00182694/.000917149. 100,000 independent exact transition draws: mean .6335244 vs .6333862; variance .09045889 vs .09063462. Gaussian finite-history conditional comparator matches independent dense covariance solve.

20 genuine 512-sample trajectories, split groups12/4/4, windows2700/900/900. 6,662-parameter MLP, fixed80 epochs, .5096s measured CPU training. **REJECT**: fails comparator gates including known-law and ridge. At horizon1 RMSE model .342989, known-law .327780, ridge .328840, persistence .335912; horizon32 .749936, known-law .732923, mean .733775. Validation-only empirical locked interval coverage88.0–91.89%. VeriPhysics callable check six PASS, four NOT RUN, coverage.6, no physical approval. No tuning on locked outcomes.

13 combined tests passed, Ruff clean on three new Python files. Data SHA256 `de566c5c05bd53f54d9a27ba8e9576830c9e2145ca123907aa6803f043add44e`; checkpoint SHA256 `281b34191d3f9f02d95dc6437b1189530c089b279dd409173e503d3e6753fc61`.
