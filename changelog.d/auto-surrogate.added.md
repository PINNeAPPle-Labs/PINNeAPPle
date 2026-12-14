- **`pp.surrogate.auto`: choosing a surrogate automatically, honestly.** Three things make an automatic search
  honest and the module does all three or it does not run. **The filter comes first**: an architecture whose
  declared geometry is not the data's is removed before the search starts, with the reason recorded — searching
  first and discarding afterwards spends the budget on models that could never have won. **The test set is not an
  argument**: `search` takes `train` and `validate` and has no parameter for a test set, so a search cannot tune
  against it by signature rather than by discipline. **The winner is the best observed, not the best**:
  `Result.claim` prints the trial count, the time and what stopped the search, and says the space was not searched
  exhaustively.

- The search space is a small explicit grid per input kind, and a test requires it to cover every input kind the
  registry uses — which is how `grid_2d_temporal` was found missing.
