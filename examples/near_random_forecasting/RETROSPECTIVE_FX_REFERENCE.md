# Retrospective historical DEXUSEU log-difference software audit

No prospective exchange-rate prediction, investment, portfolio, trading strategy, returns or gains claims. This companion leaves the original source preset untouched and does not use live feeds. It uses the exact **existing pinned** historical source, retaining original unit convention: 100 times the difference of logarithms of successive quoted USD-per-EUR observations, missing quotes excluded. This measures single future historical observation log-differences at legacy horizons, not cumulative returns. Source authenticity: datasets/exchange-rates commit `c023dd8b8f879610641a7391c0394c3bbb42d0f7` and SHA256 `68349ef41ecc0cf35fa00ba0d9d63ec93b45a5182c37d2bb9a368fcd654bfeaa`. Pinned datapackage declares ODC-PDDL 1.0; primary source Board of Governors H.10 via [FRED series DEXUSEU](https://fred.stlouisfed.org/series/DEXUSEU) declares public-domain data with citation requested.

Pre-existing legacy results include portions of this series; this is **not untouched new market data** or independent economic validation. Fixed retrospective cutoff 2024-12-31, chronological groups train 1999–2014, dev 2015–2019, locked historical 2020–2024, no crossing boundaries (including preceding quote for first log-difference). No current or future inference endpoint. One historical path, overlapping windows, no IID conformal guarantee. Fixed 32-observation history, five original horizons, 80 epochs, train-only input standardization, mean/ridge, zero and persistence comparators. Validation-only empirical marginal intervals, no locked tuning. Callable VeriPhysics contract only; no physical or financial approval. The independent algebraic identity checks log-difference telescoping and chronology, not irreducibility or economic laws. Reporting a failed baseline gate does not prove unpredictability.

Offline historical-only execution:
```
python -m examples.near_random_forecasting.retrospective_fx_reference --source /path/to/exact-pinned-daily.csv --out results/fx_historical --generate-only
python -m examples.near_random_forecasting.retrospective_fx_reference --out results/fx_historical --fit-existing
```
No benchmark source payload or weights are committed to this PR. Actual historical evidence and private checkpoint saved separately. No fabricated CAD or synthetic substitution. 


## Measured retrospective audit

Actual pinned bytes verified against SHA256. 6,520 observed quotes, 1999-01-04 to 2024-12-31; historical train/dev/locked windows 1,985/599/599. No replacement/synthetic series. Algebraic telescoping error (1.066\times10^{-14}). 6,597 parameters, fixed 80 epochs, .3852s measured CPU fit.

**REJECT**: neural historical RMSE exceeds zero, train mean and ridge at every one of five horizons; beats persistence only. At horizon 1, RMSE model .520691, zero .461581 and ridge .467073. At horizon20, model .531223, zero .476792 and ridge .483428. This benchmark does not establish irreducibility or a trading conclusion. Historical interval coverage from validation-only residuals 89.65–92.49%, no independent-window guarantee. VeriPhysics callable contract 6 PASS/4 NOT RUN coverage .6; no physical or economic validation.

11 combined tests passed, Ruff clean. Transformed dataset SHA256 `1f22ccba044a9cf3898aba8d1c34964eef61771a96f433c15bedc9ae818cfac2`; checkpoint SHA256 `a5d169fcb0ac9be69145d3bd00c44bb8d501f2cbc97a11caee2c5f046ef3c37e`. 
