# Retrospective historical entertainment category count software audit

Pure historical aggregate count study only. No current platform query, prospecting, manipulation, media/audio/lyrics, user identification or future count prediction. Source pinned by the original preset: Kaggle datasnaek Trending YouTube Video Statistics, original data card [CC0 Public Domain](https://www.kaggle.com/datasets/datasnaek/youtube-new), fixed copy commit `5dc260b68ed054ba460b53817faa0158e9367c5f`, SHA256 `09b4eb71295752705e472ebefeac9d2afab4177b7a818af795dea62744a48eb2`. The extractor streams the existing pinned CSV for integrity but reads only date and numeric category for aggregation; it neither stores raw rows nor inspects or retains identifiers, titles, tags, descriptions, media, views or likes. Only daily category-24 count, total rows and date retained. No raw source records or model weights published in PR. Original data semantics count entries, not unique people or videos; no platform-wide generalization.

Fixed blocks 2017-11-14–2018-02-14 (train), 2018-02-15–2018-04-07 (dev), 2018-04-08–2018-06-14 (locked). Original study used parts of this data so not a newly unseen historical dataset. Legacy horizon numbers (1,2,3,5,7); this separate protocol requires each 16-day history and all target days contiguous in the calendar and contained within its block. Missing days excluded, not imputed. One short retrospective series, overlapping windows, not IID calibration. Fixed 80 epochs, train-only scaling, mean/ridge plus persistence comparators. Count bounds [0,200] are a declared aggregate source contract, no rounding or clipping model scores. Interval radii from validation residuals only; no formal coverage guarantee. Callable VeriPhysics check not physical or causal validation.

```
python -m examples.near_random_forecasting.historical_count_reference --out results/historical_counts --generate-only
python -m examples.near_random_forecasting.historical_count_reference --out results/historical_counts --fit-existing
```
No synthetic substitute, no artificial CAD. Actual aggregate data, source digest, metrics, image and private model retained.


## Actual retrospective audit

Verified stream SHA256 before retaining daily aggregates. 40,949 rows reduced to 205 observed dates, 9,964 category-24 entries, count range 36–63, max total200. Eight missing days agree with legacy metadata. Calendar-purged windows 47/30/40, a very small and dependent series; no claim of independent statistical significance. No raw source file persisted.

5,573-parameter MLP, fixed80 epochs, .0293s measured CPU fit; train input standardized, raw count loss. **REJECT**: numerical optimization with this budget and representation performs poorly; all three ordinary baselines win every historical horizon. At horizon1 RMSE model47.6361 vs mean6.6469, persistence2.4393, ridge2.8320; horizon7 model47.0445 vs mean7.3906, persistence5.2225, ridge7.0663. No adjustment after evaluating locked. Count bounds passed but empirical interval coverage90–95% is achieved with very wide dev-only radii (~51.8–53.3 counts), not a useful uncertainty claim. VeriPhysics callable and bounds checks 7 PASS/3 NOT RUN, coverage .7, no physical validation.

Six combined tests passed; Ruff clean. Aggregate-only dataset SHA256 `1fae214e03b9e981d58dfe37e844e51e2950f3624aeaad4109b2df8190d007d5`; checkpoint SHA256 `7d71a92f5aabd4494d593bcd7aeddc20d72461941aa9f50ee1640d67a2de2f5d`.
