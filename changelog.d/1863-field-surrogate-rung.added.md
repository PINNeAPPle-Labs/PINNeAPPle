- The `physics_ai` surrogate rung can train a model of the solution **field**, not only a regression on one swept
  input: `StudyContract.surrogate_kind` (also `pp.study(..., surrogate_kind=...)` and
  `python -m pinneapple_intent run --surrogate field`) selects between `response_surface` — the cheap default, which
  is unchanged — and `field`. `pinneapple_intent.field` exports the solver's solution as a
  `PhysicsDataBundle` (`FieldSweep`, axes `case` and the family's coordinate), trains every candidate on it at
  **equal budget** through `pinneapple_arena.regimes.run_regime_arena` (one split, the same optimiser steps, the same
  seeds, `keep_models=True` to keep the fitted models), scores each on designs held out of its fit and puts each
  prediction through `pinneapple_veriphysics.surrogate_gates`; the residual limit is twice the residual of the
  solver's own fields, so a gate the reference cannot pass never decides anything. The selection rule is stated in
  the report and enforced by `select`: the lowest held-out error **among the candidates that kept the physics** — a
  field model that is close in relative L2 and breaks the equation is reported with its numbers and is not the
  answer, and when none is eligible the study's decision is REVIEW. `pinneapple_veriphysics.surrogate_gates` gains
  `axes=` (a steady field is `("case", "x")`, not `("t", "x")`) and the `conduction` residual operator, and the
  residual is normalised by the gradients the equation differentiates (a case index is not a term of anything). The
  heat-wall family reports, for one family, the equal-budget table, the held-out error, the physics checks and the
  decision that follows them; on this family the linear-in-design model wins and the neural candidates are close in
  L2 and fail the residual and the wall's conduction/convection balance.
