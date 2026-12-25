# Gaussian random-walk mathematical null forecast

Independent academic benchmark related to the existing `forecast:random_walk` preset. Legacy unit Gaussian increments, zero observation noise and unit time step retained; legacy API untouched. No financial, trading, or operational interpretation.

```sh
python run.py --out evidence --generate-only
python run.py --out evidence --fit-existing
python -m pytest test_run.py -q
```

Twenty genuine independent standard-normal increment paths, 1,201 samples per path (matching the legacy convention that the first sample is the first cumulative increment). Actual group split 12/4/4 train/dev/locked, 6,924/2,308/2,308 causal windows; adjacent windows are dependent. The exact process has independent increments, so a step-h future cumulative increment has mean zero and variance h. The optimal conditional squared-error forecast is the current state (persistence), and population irreducible RMSE is sqrt(h). No estimator can reduce the population noise floor using the past. A finite test may fluctuate above or below it.

Independent exact increment reconstruction rejects tampering. Across mutually nonoverlapping blocks within each horizon (different horizons overlap), the measured variances h=1/4/10/20/40 are .995409, 4.017004, 10.014788, 21.063113, 39.576379. Maximum mean standardized discrepancy .33861; maximum variance discrepancy 1.3015 standard errors. All ten predeclared native moment gates pass (4 standard-error thresholds). No time-step refinement applies to an exact discrete-time transition.

## Fixed 80-epoch null test

5,061 trainable parameters, GELU MLP 8→64→64→5 using eight past increments, predicting future increments over horizons 1/4/10/20/40. Seed9231, Torch CPU 2.16, AdamW fixed 80 epochs; train-only normalizers and ridge (lambda 1), persistence the known conditional mean. No future inputs or locked selection. Development-only marginal 90% intervals compare absolute-error quantiles to analytic Gaussian intervals. Correlated windows invalidate formal IID coverage guarantees.

| Horizon | MLP RMSE | Train ridge | Conditional mean | Population irreducible RMSE | Dev empirical locked coverage | Exact Gaussian locked coverage |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1.005579 | .997696 | .996997 | 1.000000 | .912045 | .904246 |
| 4 | 2.036332 | 2.017266 | 2.014923 | 2.000000 | .887782 | .896447 |
| 10 | 3.227488 | 3.188642 | 3.184649 | 3.162278 | .890815 | .890381 |
| 20 | 4.605504 | 4.563397 | 4.557484 | 4.472136 | .884315 | .893847 |
| 40 | 6.327164 | 6.294278 | 6.279765 | 6.324555 | .885615 | .902946 |

**VeriPhysics REJECT**: 15 passed, 5 failed (all five comparisons against optimal conditional mean), 1 not run (physical validation). This is the expected scientifically meaningful negative result; choosing persistence is correct for this exact stochastic null, not escalating network capacity. No claim of forecastability or actual physical qualification. The finite sample is not a formal statistical test of superior population performance.

Data SHA-256 `0ee2a3c0adc2488f783f92a71bcb5de95c7e5a20f793f4636f6d0695d3f26544`, model `41cca87f299e6eaea53510224f9d2a06b82acc5a281c96a07fd52991270a12e5`, report `a8582f25ef9b9ddae30a3fadb51f443c16bfe756a7c8724da99db6f1f810987d`. Frozen data include actual increments/time/state; artifacts retain checkpoint, train-only transforms, predictions, group/origin, dev interval and theoretical width, curve, plot and content hash manifest. Fit-existing refuses to overwrite checkpoint and verifies raw checksum. Two focused tests passed, Ruff clean. Code and generated mathematics Apache-2.0; no physical geometry/CAD.
