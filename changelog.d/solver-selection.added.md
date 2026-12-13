- **`pinneapple_physics.solver_selection.select` refuses before it ranks.** The orchestrator already ranked
  solver families against their documented scope and probed which are installed; what was missing was the
  refusal — a selector that ranks a problem that cannot be solved produces a confident answer to the wrong
  question. `select` runs the consistency check first and refuses on any error, naming each one, then ranks.
  `available()` is a measured probe (solver binaries on `PATH`, importable meshing/FEM packages, the library's
  own families), never an assumption, and what is absent is reported beside the choice along with the
  orchestrator's own caveats.
