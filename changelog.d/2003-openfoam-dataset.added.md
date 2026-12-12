- The OpenFOAM case-to-dataset reference pipeline (#2003): `pinneapple_simulation.pipelines.openfoam_dataset`
  takes a case from its dictionaries to a checked `PhysicsDataBundle` in one command
  (`python -m pinneapple_simulation.pipelines.openfoam_dataset --kind slab --param T_left=2 --out runs/slab`, or
  `--config` with the `config.json` a previous run wrote). It pins the solver environment (the `bashrc` from
  `meshing.registry.bashrc_padrao`, the OpenFOAM version, the SHA-256 of every executable, one digest over the
  record), checks the case before spending a solver on it (the repository's pre-flight rules on the dictionaries and a
  real `checkMesh`), runs it bounded (each command in its own session, a timeout that kills the solver and not only
  the shell, and a failure that comes back as a record), extracts the fields, the residuals and the continuity error,
  and writes the standardised arrays with SHA-256 provenance and both gates and case checks in one report. Two cases:
  the lid-driven cavity (`simpleFoam`) and a conduction slab (`laplacianFoam`) whose steady answer is a straight line.
  Every check carries a sentence saying what passing it establishes, and the report states the claim as numerical
  convergence, never as experimental validation.
