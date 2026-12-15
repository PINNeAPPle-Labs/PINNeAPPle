- **Fixed:** `pinneapple_physics.solver_selection.available()` now asks each backend's own probe instead of
  re-implementing the search on `PATH`. It reported `calculix: False` on a machine whose CalculiX runner finds and runs
  `~/ccx-env/bin/ccx`, because `ccx_executable()` (the function `run_ccx` uses) also looks in `$PINNEAPPLE_CCX` and
  the local prefixes a package manager uses; the ranking in `select()` then dropped a family this machine can
  execute. The same applies to `su2` (`$SU2_RUN`, `~/su2/bin`), `elmer` (`$ELMER_HOME`, the project image) and
  `openfoam` (an install that has to be sourced before `simpleFoam` is on `PATH` at all). One probe per family, and
  it is the probe that decides whether a case can run.
