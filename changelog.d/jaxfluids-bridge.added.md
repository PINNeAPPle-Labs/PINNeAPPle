- **Added** `pinneapple_simulation.external_solvers.jaxfluids`: a bridge to JAX-Fluids (Bezgin et al., CPC 282, 2023)
  for 1-D compressible flow, installed from its git repository as the optional `[jaxfluids]` extra because the package
  is not on PyPI. It writes the case and numerical setup from the numbers — the two states of a Riemann problem, the
  domain, the end time, the CFL and the ideal gas — runs it, and reads the newest frame back into the neutral
  `SolverResults` schema (`to_upd()` for the rest of the library). `forward_and_grad` differentiates a caller-supplied
  scalar functional with respect to the six initial-condition parameters through the solver's own feed-forward path,
  and `forward_and_tangent` gives the same derivative in one direction by forward mode. Measured on the Sod shock tube:
  the L1 error against this repository's exact Riemann solution falls at observed order 0.86–0.97 over 50–400 cells
  (first order across the discontinuity, as it must be), and the gradient agrees with a central finite difference to
  2e-8 after one step and to 2.9e-3 after 200, the reverse pass drifting where the tangent does not; the tables and
  the commands are in `benchmarks/jaxfluids/RESULTS.md` and the guide is `docs/guides/jaxfluids.md`. Two-phase flow is
  not bridged, and the solver is not yet registered in the external-solver contract.
