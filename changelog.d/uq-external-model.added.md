- **Uncertainty for a model PINNeAPPle did not train** (`pp.uq.external_uq`, `pp.uq.ExternalUQ`,
  `pp.uq.ExternalModel`, `pp.uq.OutputSpec`, `pp.uq.MissingIngredient`): a `torch.nn.Module` or plain callable trained
  elsewhere is put behind the contract the heads already use (`X -> prediction`, `pinneapple_analysis.uncertainty
  .external`) and composed with `UQFramework`, so `predict` returns the same `UQPrediction` and `assess` the same
  `UQAssessment` with coverage, calibration, cost, domain gate and verdict — no library model, wrapper or training
  record. `OutputSpec` reads a tensor, a tuple, a mapping key or an attribute (`ModelOutput.y`) as the caller declares,
  and a wrong number of rows is an error rather than a silent reshape. Each method names the ingredient it is missing
  instead of returning a width that looks calibrated: conformal refuses without held-out residuals (`X_cal`, `y_cal`),
  an ensemble refuses with fewer than two models, MC dropout refuses a model with no dropout layer to sample, and the
  methods that need the model's own artefacts (Laplace's last layer, the PDE residual, group labels, a GP) refuse with
  a pointer to `UQFramework.fit`. An external model is sampled as its owner configured it — nothing is injected: dropout
  in `eval()` gives a width of exactly zero, which `predict` states with the reason (the new `UQPrediction.note`)
  rather than passing off as an estimate. Measured on a `torch.nn.Module` defined in the test, trained there and never
  seen by the package: split conformal at 0.9 over 200 held-out cases covers 0.870 (Wilson 0.816–0.910, half-width
  0.273); `UQFramework.fit` now also takes `head=` and an optional calibration split, for an estimator the registry
  does not know.
