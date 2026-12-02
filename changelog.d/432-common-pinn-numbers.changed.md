- **The three classic PINN benchmarks write their errors, one of which does not pass** (#432).
  `examples/benchmark_suite/16_common_pinn_examples.py` now seeds the run, times the three solves and writes
  `_out/common_pinns/common_pinns_summary.json` with limits set before the run. Two of the cases have exact
  references — Burgers through the Cole-Hopf integral, which the script evaluates by quadrature and checks against the
  antisymmetry the problem imposes (4.5e-16), and heat against `sin(πx)sin(πy)`. Poisson has no closed form for two
  Gaussian sources, so its three checks are the properties the exact solution must have: zero on the boundary, odd in
  x and even in y. `repo_results` gains `classic_pinn_benchmarks`, which imports all seven checks as written; the run
  ends in `failed_validation` because the Dirichlet residual is 2.6 % of the peak against a 2 % limit, and the import
  keeps it that way. Measured: Burgers 0.068 against 0.15, heat 0.0018 against 0.05, symmetries 1.4 % and 1.1 %
  against 2 %.
