- **`pp.uncertainty.inventory`: every method with what it measures, and a number that carries its label.**
  Fifteen methods — Monte Carlo, Latin hypercube, Sobol, bootstrap, group bootstrap, jackknife, ensembles, MC
  dropout, conformal, GP, quantile, PCE, GUM and the decomposition — each labelled `aleatoric`, `epistemic` or
  `total`, with its implementation resolved and its availability measured. `Estimate` is a number that carries
  its label, and `combine` **refuses** to add an aleatoric and an epistemic estimate unless the caller states
  the independence the quadrature sum assumes — because that sum produces a number that is neither.

- **`pp.uncertainty.report`: coverage and width together.** Either alone can be made to look good: coverage by
  widening the interval, width by narrowing it. The level is admitted only when it lies inside the exact
  two-sided binomial interval of the observed coverage — a one-sided lower bound would make the 95% level
  unreachable in principle, since a measured 95% always has a lower bound below it. `compare` shows what a
  recalibration bought and the width it cost.

- **`group_kfold`, `leave_one_group_out` and `fidelity_split`.** A single hold-out cannot answer "how does it
  do on a shape it has never seen" or "on the expensive level". All three keep whole groups on one side, and
  the fidelity ladder sorts numerically so level 10 is the highest and not the string that sorts last.

- The status checker now refuses a duplicated acceptance criterion: phase 21 carried two, one verified and one
  not, which inflated its denominator.
