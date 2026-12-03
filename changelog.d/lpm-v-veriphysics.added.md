- **The VeriPhysics becomes transversal, and the two gate tables stop contradicting each other.**
  `pinneapple_veriphysics.verify(stage, artifact)` is one door over the five stages the campaign names: `data` (digest
  and units), `geometry` (the discretisation is coherent), `training` (the split applies and the model carries its
  normalizer), `evaluation` (the card's gates, as recorded) and `publication` (the licence permits the declared use and
  the evidence is sealed). `Report.require()` fails closed. Every stage delegates to the code that already decided --
  the bundle's `verify`, the split's `check`, the card's gate table, `spdx_problem` -- so this is a facade, not a
  second implementation.
- A status vocabulary that says what it means: `not run` is a check that should have run and did not, and it fails the
  stage; `not applicable` is a family declaring it has no such physics, and it is neutral but still printed. Collapsing
  the two is how "not applicable" became a quiet pass.
- **`trust.point_gates` no longer contradicts the card.** It waited for an `identity_checks` hook that none of the
  seventy families defines, so it reported conservation, boundary and residual as "not applicable" for everyone while
  `lpm_stages.gates` ran them for the twelve families that declare `field_integral`/`field_boundaries`/`field_residual`
  -- a reader of that table concluded the model had no physical checks; the card said otherwise. The table now takes
  `evidence` (the gates the card recorded) and reports those, and without evidence it says "not run" with the reason
  instead of making a claim about the family. One test was updated because it asserted the old status.
