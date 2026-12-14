Verification, validation and acceptance are now three answers with three entry points, instead of one verdict
computed from everything at once — `pinneapple_veriphysics.stages`.

* **`numerical_verification`** fits the observed convergence order and compares it with the order the scheme claims.
  Two refinements are `unvalidated`, not a pass and not a failure: a claim that was never measured is not a claim
  that was refuted.
* **`model_validation`** takes `metrology.Evidence` and requires it to be experimental. Agreement with another
  discretisation or a closed form comes back `unvalidated` with the reason and a pointer at
  `numerical_verification` — it is not silently downgraded to "weak validation", and a bare float is a `TypeError`.
* **`application_acceptance`** takes the two earlier `StageVerdict` objects, not numbers: handing it a float raises,
  handing it the two verdicts in the wrong order raises, and an earlier stage that is `unvalidated` makes the
  acceptance `unvalidated` rather than approved. It also refuses a use outside the applicability envelope, and a
  validation residual wider than the margin the use allows.

`StageVerdict` uses the library's own vocabulary (`validated` / `failed` / `unvalidated`), so nothing invents a
fifth word for the same four states.

The stage-gate table caught up with the phases that closed it: **geometry**, **inverse**, **multiphysics** and
**twin** now name the gate that settles them — a STEP round trip measured before and after, the identifiability
study's PASS/FAIL check records, `multiphysics.System.check()/order()/validated()`, and `Twin.validate()` against
the envelope its package was calibrated for. `ungated()` is empty for the first time.
