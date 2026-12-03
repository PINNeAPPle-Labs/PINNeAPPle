- `pinneapple_data.split_artifact`: the split becomes a file. `SplitArtifact` carries the indices, the method, the
  seed, the **SHA-256 of the dataset they were made from** and the groups they were built on; `read` gives the same
  rows back, and `check()` refuses an artifact applied to another dataset, to a different row count, or one that
  shares a row between two parts or silently drops rows. Four splits, not one: `random`, `group` (by geometry, by
  operation or by case, through `derive_groups`), `time` (checked as ordered rather than assumed) and `regime` --
  with `extrapolation` holding one whole band of a dimensionless number out of training, which is the only split that
  answers "does this work in a regime it has not seen".
- The normalizer travels with the split: `fit_normalization` fits on the **training rows only** and stores the
  statistics in `split.json`, so a model loaded by somebody else normalizes the way it was trained. A column that is
  constant in the training half is recorded as constant with `std=1` instead of dividing by zero.
- `Splits` (the `contracts` dataclass with explicit ids or fractions) stops being dead code: `apply_splits` resolves
  explicit ids to row numbers and refuses an id that appears in two parts -- the check the contract never made, since
  it only validated that the fractions added up.
- `check_no_leakage` makes the group split's purpose provable: the same body under several conditions is one group,
  and a random split of it is a held-out score that is really a training score.
