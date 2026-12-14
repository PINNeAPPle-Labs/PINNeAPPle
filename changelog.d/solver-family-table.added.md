Every discretisation family in one table, with the entry point that backs it and the status the catalogue records
for it — `pp.solvers.families()`, `.family(name)`, `.describe(name)`, `.summary()`.

*Reachable* is measured, not asserted: `Family.implementation()` imports the module or looks the name up in
`SolverRegistry`, so a solver whose module stopped importing shows up as unreachable with the error instead of
quietly dropping out of the list. The PDE families resolve to their registered solver classes (FDM, FEM, FVM,
spectral, LBM, SPH, meshfree RBF collocation); ODE, DAE, eigenvalue and symbolic resolve to the function that is
actually the entry point (`numerics.ode.rk4`, `numerics.linalg.lanczos`, `symbolic_pde.pde_from_sympy`).

*Catalogue status* is read from `pinneapple_catalog.method_status`, which is the only place in this project that
decides the word validated, and a family takes the **weakest** status among the methods behind it: SPH comes back
`untested` because S6 is, and the FDM family covers the beam-BVP and eddy-current variants rather than only S1.
A family with no catalogue entry (eigenvalue, DAE) says `not catalogued` instead of borrowing the word from a
neighbour.

BEM is **declared absent** with its reason: no boundary-element implementation exists in this library and the
catalogue holds no method for one. That is the answer a reader needs, and it is better than leaving them to assume
one of the twenty solvers in `numerical_solvers` is it. `summary()` reports the gap as a number (`unreachable:
["bem"]`).
