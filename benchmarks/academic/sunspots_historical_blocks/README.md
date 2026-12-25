# Historical yearly sunspot-number backtest

Independent chronological audit related to the existing `forecast:sunspots_yearly` preset. Existing loader, APIs and prior studies are unchanged. This is a retrospective statistical test, not a future solar-activity forecasting system or physical validation.

## Authentic source and strict chronology

Same exact public-domain NOAA National Geophysical Data Center historical aggregate already used by the legacy preset, as distributed by [statsmodels v0.14.4](https://www.statsmodels.org/v0.14.4/datasets/generated/sunspots.html). The source is [the pinned CSV](https://raw.githubusercontent.com/statsmodels/statsmodels/v0.14.4/statsmodels/datasets/sunspots/sunspots.csv): 2,944 bytes, SHA-256 `f67889b1d9002cd5227f0e0ef54e35b419cdd85a31279adef6f73fb41e5c0a9b`, checked on actual download. 309 annual observations 1700–2008, `YEAR` and `SUNACTIVITY`, yearly sunspot number in source-native units, no synthetic supplementation, missing years, new observations or alignment to newer revised source series.

```sh
curl -fsSL https://raw.githubusercontent.com/statsmodels/statsmodels/v0.14.4/statsmodels/datasets/sunspots/sunspots.csv -o sunspots.csv
python run.py --data sunspots.csv --out evidence
python -m pytest test_run.py -q
```

Train 1700–1889 (190 observations), development 1890–1949 (60), locked retrospective 1950–2008 (59); 174/44/43 valid windows after strict purge at block boundaries. Every input and all targets are contained in exactly one chronological block, with no shared raw years between train/dev/locked windows. Twelve historical observations including origin, horizons 1/2/4/5 years. A fixed seasonal 11-year baseline is causal for all four horizons. Adjacent origins overlap and the series is one historical record; the same public source and part of the historical assessment interval have appeared in prior repository studies, so this is a new strict protocol, **not** prospective independent validation or unseen data in the broader project.

## Fixed retrospective fit

Torch CPU2.16, seed9231, MLP 12→16→4 GELU with 276 parameters, AdamW fixed 80 epochs (no locked selection). Train-only scaling mean 44.08, std 35.0433 and ridge lambda1, train mean, persistence and 11-year seasonal comparator. Development-only empirical 90% intervals based on absolute errors; no IID assumptions or formal conformal guarantee.

| Horizon (years) | Network RMSE | Ridge | Persistence | Seasonal 11 | Train mean | Empirical locked coverage |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 23.6794 | 18.4879 | 30.2624 | 36.2217 | 53.1498 | .5814 |
| 2 | 32.5679 | 25.1534 | 53.4235 | 35.8957 | 53.1853 | .5814 |
| 4 | 33.9263 | 28.8170 | 83.7420 | 35.8891 | 53.3517 | .7209 |
| 5 | 35.0846 | 29.3541 | 88.8554 | 35.9640 | 53.5379 | .7442 |

Negative predictions observed at 1/2 years, retained without clipping; model underestimates historical values (bias −16.33, −22.97, −21.27, −17.54). Ridge wins all four horizons. Coverage fails all four local minimum .80 gates. **VeriPhysics REJECT:** 2 passed, 10 failed, 1 not run (physical validation). Do not infer future forecasting ability, robustness to revised observations or engineering utility. No model tuning on locked results.

Private evidence archive includes original public-domain CSV, normalized-window source dataset plus raw chronology, model checkpoint, normalizers, learning curve, predictions, plot, report and checksums. Dataset SHA `cf15e73aa327e377232acc21496c7d3423bc74ea48c2ef6249df9aeb528e35ce`; checkpoint `93fdf245ae9c0c641cb9c2f4522345304e96c7d510bd217d8c59ef468482ea30`; report `8ef446108a7ff2d70a783e88f01e0c235a55554fcb19b2df7bdcdc4b07195add`. Two tests passed and Ruff clean. Code Apache-2.0; original data public domain, attributed to NOAA NGDC via statsmodels. No geometry, numerical PDE or CAD applies.
