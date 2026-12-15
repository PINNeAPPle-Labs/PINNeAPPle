**`pinneapple_neural.surrogate_interface`** now drives every registered architecture through the six verbs, and
measures it instead of asserting it. `audit()` went from 47 to **99 of 107** build-and-answer; the remaining eight
are the `noether_*` wrappers and they are **BLOCKED**, not broken: `emmiai-noether` 2026.4.0 on PyPI requires
Python >= 3.12 and this interpreter is 3.11.

What was in the way was a contract, not a missing engine. The generic build now supplies the sizes a family asks for
(`SIZES_BY_MODEL`), the component it wraps (`PARTS_BY_MODEL`: a small MLP backbone, an identity projector, an FNO
operator, the covariance matrices and system function of a filter, the forecast configuration of `ts_fno`), the batch
its registry kind is too coarse to describe (`_batch_override`), and removes the kwargs a model takes itself
(`DROP_BY_MODEL`). A forward is now called by whichever convention the model follows — the shared `forward_batch`,
the signature's minimal call, then with the batch's optional arguments — instead of by one convention assumed for all.
A projection (POD, DMD, SINDy) answers only after `fit()`, so the probe fits it when it says it is not fitted; `train`
on such a model calls `fit` and returns an empty history, because there is no epoch to report. A filter, which has
neither a parameter nor a `fit`, raises `NothingToTrain` rather than a number invented for it.

Three defects surfaced on the way and are fixed in the library, not papered over here:

- `as_tensor` only knew `.y`, so an autoencoder's `AEOutput.x_hat` and the latent-predictive `.predicted` read as
  "no prediction at all"; it also reads a per-subdomain list now.
- a fitted estimator saves its tensors as placeholders and grows them when fitted, so `load_state_dict` refused the
  checkpoint the same model had just written — POD, DMD, HAVOK, SINDy, VAR, ROMHybrid, OperatorInference and the
  reservoir family all failed the round trip. The file now records whether the model was fitted, `restore_state`
  assigns the tensors by name, and the loaded model has to answer the same batch or `load` is reported as failed.
  HAVOK's fitted basis was not in its `state_dict` at all; it is a buffer now.
- `export` could only trace a single-tensor input, so every dual-input operator failed to export. It now traces the
  whole canonical call, including keyword-only tensors.

`verbs_audit()` runs all six verbs on every architecture, one call each: **build 107, save 107, predict 99, evaluate
99, load 99, train 95 (+4 refused as `NothingToTrain`), export 56 (+47 refused by contract — a representation that is
not a tensor cannot be traced)**. Still open: `export` of `hamiltonian_nn` and `symplectic_ode_net` (torch cannot
trace a forward that differentiates itself) and of `pinnsformer_paper` and `transolver_lite` (the traced graph differs
across two calls, so a written file would be unchecked).
