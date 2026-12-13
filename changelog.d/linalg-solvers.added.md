- **`pp.linalg` now solves linear systems.** The six families were implemented in
  `pinneapple_analysis.numerics.linalg` but reachable only from there, so `pp.linalg` — the name a user
  types when looking for "how do I solve Ax = b" — offered operators and POD and nothing to solve
  with. LU, Householder QR, Cholesky and CG/GMRES/BiCGSTAB are now re-exported as the same objects,
  with `pp.linalg.SOLVERS` stating what each one requires and the reference test that settles it.
  Every method is checked against `numpy.linalg.solve`/`lstsq`, and the precondition failures are
  tested too: a non-SPD matrix for Cholesky, a spent budget for GMRES.

- **`cholesky` refuses a non-symmetric matrix.** The factorisation reads the lower triangle only, so a
  non-symmetric input used to return the factor of a *different* matrix — the one obtained by
  mirroring that triangle — and every downstream solve was wrong without a word. It is now a
  `ValueError` naming the entry that differs most.
