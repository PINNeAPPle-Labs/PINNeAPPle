- **Simulation and decision acceleration** (#1838): `pinneapple_industrial.acceleration` answers the same engineering
  decision as a finite-element run, faster, and refuses the questions it cannot answer. The case is a heat-spreading
  base plate (`laplace(T) = -q'''/k`, four clamped edges) solved by the library's own P1 elements through
  `pp.solve(problem, "fem")`, with its closed form — the Fourier series of the same boundary-value problem — as the
  independent reference: the solver is 8.8e-4 relative L2 from it and the grid-convergence index puts the peak rise
  within 0.06 % of the Richardson value at observed order 1.76. `run_study` measures the solver's wall time per design
  (`perf_counter`, split into the linear solve and the whole evaluation), builds a maximin design of experiments
  through `pinneapple_autolab.study.campaign`, writes the dataset with a **leakage-safe** split (a whole material
  family is held out of training and scored as an extrapolation region), compares the scalar and field families at
  equal data with cross-conformal 90 % intervals from `pinneapple_autolab.study.benchmark`, and holds the *predicted
  field* to the equation, its boundary values and conservation with `pp.trust_card`. The decision layer
  (`DecisionSurface.decide`) returns the peak, the calibrated interval and a three-way verdict against the junction
  limit, or refuses: `pinneapple_veriphysics.ValidatedDomain` gates it with measured evidence (the solver's own error,
  its residual, the model's calibrated half-width) and answers out-of-domain queries with the reason they were
  refused. The documented 96-design run on this machine measured 0.961 s per design for the solver against 0.11 ms
  per decision (9102x on the same designs), 2.16 % mean and 6.35 % worst relative error on the held-out peak rise,
  residual 5.2e-2 against the solver's 6.8e-3 on the same grid, 4/4 verdicts agreeing with the solver, and every
  out-of-domain query refused; the training cost, the amortisation and the reach the conservative gate costs are
  reported with it. `label="MVP"`, `validated=False`, six limitations — no measurement of a real heat sink and no plant
  data, and no speedup appears anywhere without the two timings next to it. Guide: the module docstring, `python -m
  pinneapple_industrial.acceleration`.
