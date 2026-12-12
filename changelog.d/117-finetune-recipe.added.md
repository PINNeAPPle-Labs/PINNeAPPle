- **A fine-tuning recipe for small datasets** (#117/K18): `pp.zoo.finetune_recipe(model, dataset=None, *, recipe,
  targets=None, scratch=True)` fine-tunes a shipped zoo model on a stated fraction of its own data (5 % by default,
  readout only, lr 3e-4, 300 epochs, early stopping on a validation slice it does not take) and reports **three**
  numbers on the untouched test split -- the model as shipped, the fine-tuned model, and the same architecture trained
  from scratch on the same rows -- against the model's own published acceptance limits. The split is leakage-safe by
  construction and a train row that is also a test row raises instead of being averaged in; `RecipeResult.claim()`
  raises `FinetuneClaimError` when the defined error was not reached, so a run cannot be reported as a success the
  numbers do not support. Measured on the shipped models: fine-tuned on 5 %, `airfoil_cst_rans_mlp` reaches Cd 0.55 %
  (target 2 %) and `heatsink_forced_mlp` reaches R 0.66 % (target 2 %), while the same architectures trained from
  scratch on the same rows miss every target (Cd 3.5 %, R 8.5 %) -- and they still miss at 10x the epochs. New
  `ZooModel.readout()`, `fit_early_stopping()` and `ZooModel.save`/`load_dir` round trip of `finetuned_from`; guide at
  `docs/guides/finetune_recipe.md`.
