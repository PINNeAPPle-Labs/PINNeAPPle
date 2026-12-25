# Historical aggregate log-view audit

Separate retrospective statistical test of the existing `forecast:youtube_us_log_views` preset; no API changes, current platform data, user targeting, optimization, prospective forecast, or media access. Source is [datasnaek Trending YouTube Video Statistics](https://www.kaggle.com/datasets/datasnaek/youtube-new), original card CC0 1.0, same pinned historical copy commit `5dc260b68ed054ba460b53817faa0158e9367c5f`, verified streamed source SHA-256 `09b4eb71295752705e472ebefeac9d2afab4177b7a818af795dea62744a48eb2`. Reuses the historical count reference's stream hashing and strict calendar window functions, but aggregates only date and numeric views, never retains individual rows, identifiers, titles, channels, descriptions, media, audio or lyrics. No raw source file written. Archive contains date, sum of listed cumulative view counts, entry count and log10 of the sum. This is not views occurring that day, unique videos, people, total platform views, or a daily growth rate.

```sh
python -m examples.near_random_forecasting.historical_log_views_reference --out results/historical_log_views --generate-only
python -m examples.near_random_forecasting.historical_log_views_reference --out results/historical_log_views --fit-existing
python -m pytest tests/test_historical_log_views_reference.py -q
```

Actual source digest matches pinned legacy; 40,949 entries, 205 observed dates 2017-11-14 to 2018-06-14, eight missing dates, maximum 200 entries per observed date, observed log10 sums range 8.14543–9.08402. Missing days not imputed. Train 2017-11-14–2018-02-14, dev 2018-02-15–2018-04-07, locked 2018-04-08–2018-06-14. Sixteen past/current observations, target horizon 1/2/3/5/7 calendar days. Windows require every calendar date throughout input and target horizon within each block; 47/30/40 valid windows, not independent samples. Data already used in previous legacy and count studies; not a new prospective record or statistically independent validation.

## Fixed actual model result

Torch CPU2.16 seed11917, fixed 80 AdamW epochs GELU MLP16→16→5, 357 parameters, train-only input and output scaling; ridge lambda1, train mean, persistence, causal weekly seasonal repeat. Empirical 90% dev absolute-error intervals, no IID guarantee. No locked tuning.

| Horizon days | Network RMSE log10 | Ridge | Persistence | Seasonal 7 | Train mean | Locked empirical coverage |
|---|---:|---:|---:|---:|---:|---:|
|1|.36523|.20936|.04825|.07270|.58574|0|
|2|.51088|.38815|.06255|.07175|.58884|0|
|3|.88750|.53542|.06662|.07151|.59098|0|
|5|1.02896|.81616|.06901|.07163|.59686|0|
|7|1.55209|1.04464|.07117|.07117|.60250|0|

**VeriPhysics REJECT:** 5 passed, 10 failed, 1 not run (physical validation). Persistence wins all five horizons (equal seasonal at horizon7); all local .80 minimum empirical coverage checks fail with zero locked coverage. Network signed bias −.35984 to −1.54543 log units observed. Poor generalization on a short nonstationary historical series is retained without adjustment. No physical approval, causal claim, platform prediction or operational utility. 

Actual aggregate dataset SHA-256 `94873cb555891316efbbb34734fd070751fae5d5bcfff4f7fca89f687d0b0768`; model `72d813b8618f8a226e7f8d9c821f4c546ad9ef7a5a41a0ab503a39b5996c89b9`; report `5bc53083cf728be133caafca28caaae3be3e3eeccc085370c2c08574e91dfbf5`. Private archives preserve only daily aggregate, source attribution/digest, actual window origins/targets, checkpoint, normalizers, predictions, learning curve, plot and hashes. Two focused tests passed, Ruff clean. Original data CC0, code Apache-2.0; no CAD or physical geometry.
