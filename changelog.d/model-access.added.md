- **`pinneapple_veriphysics.access` says what a verification can reach on a model it did not train.**
  The adapter already refused to call an unrunnable check a pass; what was missing was the answer
  *before* running anything. The descriptor derives predictions, analytic vs finite-difference
  gradients, state and units from the model itself, and states that architecture, training data and
  governing equations are **not reachable** rather than unknown — the difference matters when the
  verdict is about credibility. `enabled(model)` lists which checks the model can attempt at all and
  `describe(model)` is the sentence a reviewer pastes.
