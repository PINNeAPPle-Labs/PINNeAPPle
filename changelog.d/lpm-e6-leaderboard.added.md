- `benchmarks/lpm_leaderboard.py`: N models on one case, seven numbers each. `lpm_compare` compares one model against
  the constant field and the nearest shape, one model per run, so "which encoder, width, depth or architecture, and by
  how much" had no command -- it meant running the harness N times and joining tables by hand. This is the table: held
  out relative L2, the generalization gap (train minus test, so a memorising model shows it), peak memory, training
  time, per-batch latency, speedup against the solver, and the PDE residual of the prediction -- the last two of which
  no LPM path measured at all, even though the measurers existed in `pinneapple_arena.fieldbench.metrics`.
- The baselines are in the table because a comparison without them says nothing: the constant field (did it learn the
  data), POD (did it learn the parameter) and the nearest design (did it learn the geometry), plus ridge as the "did
  you need a network" control.
- The default case is the exact steady channel flow, and its first row is the closed-form solution as a candidate. That
  row has to read `1e-12` on the error and on the residual; if it does not, the split, the grid or the residual is
  wrong and every other row is a fact about the harness. On that family the field is one shape scaled by `G·H²/2`, so
  POD and ridge agree to floating point (`1e-8`) while both beat the constant field by 4x -- the table says *what* was
  learned, not only that it learned something.
- A residual column earns its place immediately: the MLP fits the samples better than the linear map (0.036 against
  0.185) and its residual is two orders of magnitude worse. Accuracy alone would have called that the better model.
