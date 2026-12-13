- **`pinneapple_data.leakage`: split by what makes samples related, and audit the result.** A random split of
  simulation data measures memorisation and calls it generalisation, because two samples that share a geometry,
  a run or a time window are nearly the same sample. `split(rows, by="geometry_id", ...)` partitions whole
  groups, `audit` names the keys that appear on both sides (empty is the only acceptable answer), and
  `audit_all` answers for every key at once. A random split is **refused** rather than offered as a fallback,
  because the fallback is exactly the mistake. It complements `pinneapple_data.splits`, which keeps owning
  the split *strategy* (`SplitSpec`, `split_indices`); this module owns the audit of the result.

- `fit_normalizer` / `apply_normalizer` fit on the training rows only, with a test that proves it: the mean
  fitted on training differs from the mean fitted on everything, which is the difference between an error
  estimate and an optimistic one.
