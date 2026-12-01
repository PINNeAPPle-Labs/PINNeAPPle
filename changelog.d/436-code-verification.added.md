- Code verification by manufactured solutions (#436): `pinneapple_analysis.verification.mms` derives the source term
  that makes a chosen exact solution solve a given operator (SymPy), runs a solver on three systematically-refined
  grids, and reports the observed order of accuracy against the scheme's formal order, with the registry of solver
  cases that run in CI and the list of uncovered solvers with the reason for each. Four cases pass: the 5-point
  Poisson, the ADI heat solve, the 1-D three-point elliptic solve (observed orders 1.98-1.99 against a formal 2) and
  a 3-D hexahedral elasticity case.
