# Gaussian white-noise mathematical null

Independent mathematical benchmark related to `forecast:white_noise`, preserving existing API and original independent standard normal scalar samples, unit time and no observation noise. No operational interpretation or physical qualification.

```sh
python run.py --out evidence --generate-only
python run.py --out evidence --fit-existing
python -m pytest test_run.py -q
```

20 independent pseudorandom paths, 1,201 values each, seed 1179231 (distinct from earlier random walk). Train/dev/locked 12/4/4 whole paths, 6,924/2,308/2,308 overlapping causal windows. Exact seeded replay and hash checks reject tampering. Each fixed-lag native audit uses disjoint pairs of samples; native audits across different lags reuse some observations and are not independent. Theoretical mean 0, variance 1, lag correlation 0, exact population optimal conditional mean 0 and irreducible RMSE 1 for every horizon. No numerical time-step approximation or mesh applies.

At lags 1/4/10/20/40, measured variances 1.003818/1.007811/1.003880/1.011451/1.024011 and lag correlations −.011566/−.004162/.026299/−.030594/−.066415. Maximum standardized mean/variance/Fisher-correlation discrepancies 1.1452/.4278/1.2669, all fifteen local predeclared 4-standard-error native checks pass. Finite moments are evidence consistent with the specified process, not a proof of randomness from an arbitrary observed sequence.

## Fixed fit

MLP 8→64→64→5 GELU, 5,061 parameters, 80 AdamW epochs, Torch CPU 2.16, seed1179231. Eight past/current scalar values, horizons 1/4/10/20/40. Train-only feature/target normalization and ridge lambda1, train mean, persistence and known optimal zero comparator. Development-only empirical marginal 90% intervals and exact Gaussian intervals centered at zero; overlapping forecast windows and repeated horizons are correlated, so no formal independent conformal coverage guarantee. No locked tuning.

| Horizon | Network RMSE | Ridge | Optimal zero | Train mean | Persistence | Dev interval coverage | Exact Gaussian coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.013783 | .994319 | .994225 | .994245 | 1.398423 | .899913 | .895581 |
| 4 | .998061 | .990267 | .989660 | .989675 | 1.374553 | .896880 | .902513 |
| 10 | .996420 | .991382 | .990596 | .990611 | 1.387092 | .898614 | .902080 |
| 20 | 1.005245 | .992467 | .992222 | .992219 | 1.410628 | .899047 | .901646 |
| 40 | .999503 | .991914 | .991812 | .991838 | 1.387412 | .905113 | .902080 |

**VeriPhysics REJECT:** 20 passed, five failed (all five comparisons against optimal zero conditional predictor), one not run (physical validation). The finite-sample RMSE can be slightly below population RMSE without implying predictable noise. The known conditional mean is correct, rather than training larger networks to fit independent samples.

Raw frozen paths SHA `ef92422944354c2f9473bfb072da1dc3fbb05e64f07a5088bbdd3a7dc62a3a83`, checkpoint `e90cf981e5653e51b8572675ed705037405eec8737b12701fe8382db824f2cd8`, report `f5f53d7838f4a11c49f5cb42d0f819bb9818a3a317ffc56ca739e6623c0ba760`. Data path/time/seed, fitted model, normalizers/ridge/interval widths, predictions/targets/group/origin, learning curve, report and chart archived. Fit-existing checks source hash and refuses checkpoint overwrite. Two tests passed, Ruff clean. Generated mathematical code/data Apache-2.0. No CAD or physical geometry.
