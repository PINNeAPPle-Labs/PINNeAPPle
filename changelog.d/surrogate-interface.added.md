- **`pp.surrogate`: one interface over every registered architecture, and the refusal that has to come first.**
  `Representation(dimensions, geometry, fields)` writes down what the data *is*; `compatible` compares it
  against the capability table and answers with a reason; `Surrogate.build` **refuses** a mismatch instead of
  reshaping the input — a graph network fed a flattened grid trains, converges, and answers a different
  question than the one that was asked. `Surrogate` then gives the six verbs (build, train, predict,
  evaluate, save, load, export) over `BaseModel` and the eight families that inherit their own base.

- **`audit()` measures the claim instead of asserting it.** It probes every registered architecture —
  builds it and runs a synthetic batch of its own declared kind through it — and reports 36 of 107 reachable,
  with the other 71 categorised: 8 blocked on an uninstalled optional dependency, 39 needing a constructor the
  registry does not standardise, 14 reading an input shape convention the generic batch does not produce, 1
  needing `fit()` first. The dominant gap is the registry's, not the interface's, and it is now named.

- Fixed `capabilities.find(dimensions=...)`: `"1d" in "any"` is `False`, so every model that declared `any`
  dimension was silently excluded from every filtered search. The match is token-wise now.
