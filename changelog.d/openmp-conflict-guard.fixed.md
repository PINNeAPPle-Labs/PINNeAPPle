Two OpenMP runtimes in one process abort it with a bare `Fatal Python error: Segmentation fault` -- no
traceback, no library named. This machine reproduced it: `import torch` loads torch's bundled
`libomp.dylib`, `import xgboost` loads the Homebrew one its macOS wheel links, and the first parallel
region in the fit kills the interpreter (exit 139). Measured here: reversed import order runs fine,
`OMP_NUM_THREADS=1` runs fine, and two wheel runtimes without torch's own (sklearn's `libomp` next to
the Homebrew one) run fine -- so the count alone is not the rule, torch's bundled runtime plus a
second one is.

`pinneapple_core.runtime_env` reports what the loader actually holds (`loaded_libraries`,
`openmp_runtimes`) and `check_openmp` raises `OpenMPConflict` naming every runtime before the call
that would die. It is wired into every place that touches a booster: `XGBoostForecaster`,
`LightGBMForecaster`, `pinneapple_estimators.tabular`, `pinneapple_arena.fieldbench.tabular`,
`pinneapple_analysis.surrogate.methods` and `pinneapple_veriphysics.model_adapter`. It is a no-op off
macOS, where the copies coexist.

`tests/test_breadth_six_packages.py` used to segfault at 4% because of exactly this; it now skips the
two booster cases with the measured reason and runs to the end.
