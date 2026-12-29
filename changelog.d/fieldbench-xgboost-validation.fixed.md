- `fieldbench.tabular` no longer reports XGBoost as always unavailable: the trial fit in `probe_family` now receives the
  validation rows that `early_stopping_rounds` requires. `feature_sensitivity` includes XGBoost again as well.
- `fieldbench.tabular.probe_family` runs the trial fit in a new interpreter on every platform. With `fork`, the trial fit
  hung until the timeout once XGBoost or LightGBM had been fitted in the same process.
