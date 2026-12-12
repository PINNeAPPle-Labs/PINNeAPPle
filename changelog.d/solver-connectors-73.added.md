- **Elmer and MOOSE connectors**: `get_solver("elmer")` and `get_solver("moose")` behind the external-solver contract,
  for a `SolverCase.conduction` (steady heat, 2-D) and -- for Elmer -- a `SolverCase.plane_cantilever`.
  `pinneapple_simulation.external_solvers.elmer` writes the `.sif` from the case values and the mesh in Elmer's own
  format (no `ElmerGrid`, so the body and boundary numbering are ours), and reads the `SaveLine` dump back into
  `SolverResults` with the error against `conduction_profile`; `...moose` writes the block-syntax `.i` with framework
  objects only and reads the CSV its postprocessors go to, with the closed-form extremes beside them. Neither binary
  exists on the machine this was written on (and there is no Docker daemon on it), so both ship with a declared,
  honest environment verdict and their writer and reader exercised by tests -- documented, with the evidence per
  solver, in `docs/guides/external_solver_contract.md`.
