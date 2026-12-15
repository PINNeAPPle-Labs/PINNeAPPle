- **VeriPhysics on a model that came from nowhere** (`pp.veriphysics.external_model`):
  `verify_external_model(model, schema)` runs on a `torch.nn.Module` or a plain callable that was not trained here
  and brings no dataset, no experiment record and no PINNeAPPle wrapper. The caller states only what the model reads
  and writes — `ModelSchema(inputs=(Field("u", unit="m/s", bounds=(0.5, 2.0)), Field("v", unit="m/s")),
  outputs=(Field("q", unit="m^2/s"),))` — and `ModelSchema.sample()` draws a seeded batch from it when no `batch=`
  is supplied; `Field(shape=...)` is the per-sample shape, so a model that reads a `(2, 3)` tensor or writes a
  `(3, 3)` one is declared and called in that shape. `adapt()` returns the same `PhysicsModel` every other check in
  the package already consumes, with `gradient_source="none"` because it exposes predictions and claims no tangent.
  The module imports neither `pinneapple_neural`, nor `pinneapple_data`, nor the training pipeline.

  What a model and its schema alone can decide runs, and it is a report of the existing kind — a `CheckReport` with
  the `pass`/`fail`/`warning`/`not run` rows `model_adapter.check_model` already produces, extended rather than
  paralleled: the output against the declared contract, finiteness, determinism under `eval`, output dtype and
  device against the model's own, sensitivity to **each** declared input (a channel that moves nothing is a wiring
  bug, not a modelling choice), the output bounds when the caller declares a range, and the caller's own residuum
  with the caller's own tolerance. Everything else comes back `NOT RUN` with the reason and what would produce it —
  the gradient audit, the stateful protocol, the bounds when no range was declared, the physics when no residuum
  was supplied — and `coverage` counts how much of the model-side set this model could answer. Nothing physical is
  invented: no residuum is put there, and a residuum supplied without `residuum_tolerance=` is refused, because the
  tolerance belongs to the equation's terms and not to the model.

  Measured on a two-inlet, one-outlet torch module written in the test: 6 of 10 rows pass (contract, finiteness,
  determinism, dtype/device, sensitivity, units), the other 4 are `NOT RUN`, coverage 60%; the same model with one
  inlet wired to a zero weight fails with *"the output does not depend on v: a dead input is a wiring bug"*; a
  module returning three channels under a one-output contract fails on the contract; a NaN output fails and leaves
  the sensitivity `NOT RUN` instead of reading a derivative off a non-finite field. The dtype and device are read
  off the model's own parameters and nothing is cast or moved — a `float32` model stays `float32`, unlike
  `from_torch`, which converts to `float64` for the gradient audit — the one change made being `eval()`, and the
  report says so when the module arrived in training mode.

  The refusal is the input side only. An object that is not callable, a schema with nothing to send, a batch whose
  width contradicts the declaration, or a model that raises when called on a synthesised probe is refused by
  `RefusedModel` with the sentence naming what is missing and what to pass instead — the probe is the verifier's, so
  it does not blame the model — while the same raise on a caller-supplied `batch=` is recorded as a `fail` row by
  the check that called it. Test: `tests/test_veriphysics_external_model.py`.
