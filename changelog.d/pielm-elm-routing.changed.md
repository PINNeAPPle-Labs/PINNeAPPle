- **Behavior:** an architecture with no trainable parameter is refused by `pp.solve(..., "pinn")` instead of being
  trained. `architecture="elm"` freezes every parameter -- its readout is written by `fit()` and by nothing else --
  so the Adam loop had nothing to move and the call returned the zero field with a loss history that looked like a
  run that had converged (measured: `u = 0.000e+00` everywhere on `burgers_1d`, at any epoch count). It now raises
  `NotSupported` naming the paths that do fit a readout, and `elm` is out of the architecture list that
  `pp.solve` and the `solve.preset` flow node offer, where it could only ever produce that result.
