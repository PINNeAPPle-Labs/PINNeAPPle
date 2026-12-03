- `pinneapple_train.surrogate_fabric`: compare trained surrogate families per target on one held-out
  split. `fit(df, inputs, targets)` fits four NumPy-only families (degree-2 polynomial, log-target
  polynomial, k-NN, seeded random-feature network) on the same training rows, reports median MAPE,
  MAPE, RMSE and R² for every candidate on the same held-out rows, and selects one per target with a
  combined criterion `(median MAPE + MAPE) / 2` under an R² floor (default 0.9) so a family that is
  good on the typical row but misses the spread of the target is not chosen. The returned
  `FabricBundle` records the choice and its reason, a split-conformal prediction interval with the
  coverage it measured on held-out rows, the validity envelope of the inputs, and serializes through
  `to_dict()`/`from_dict()` or `save()`/`load()` to identical predictions without the training table.
