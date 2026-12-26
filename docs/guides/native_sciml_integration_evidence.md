# Reviewed Core integration: native conditioning and civilian SciML/intent

Exact reviewed base 6b80f273570f49d0e61700dac6cec3451b408902; current Core main delta versus original b0ec0a4: 37 commits and 29 files, none overlap these owned drafts. This integration contains exact #4066/#4067/#4068/#4070/#4071/#4072/#4073; excludes contributor/unrelated PRs. Only common path tests/test_intent_study.py had distinct test updates, all nine exact hunks preserved. The per-file manifest records source hashes.

## Actual integrated evidence

A clean exact public Git checkout was reconstructed and the 34 changed paths verified by git blob hash against the integration tree. Python 3.12.16 and actual PyTorch 2.6.0+cpu installed in isolated venv, pytest 9.2.0. Both focused suites exited 0:
- 65 passed, 6 skipped, zero failures across all seven draft test suites (native physical scaling/metrics, Julia and JAX adapters, fail-closed inputs, civilian request/range integrity, water pipe sweep, heat/beam adequacy, intent field surrogate).
- 42 additional existing regressions passed, zero failures (public solve options/box boundary, intent science and study).
- 107 total passing tests. Six optional native Julia Lux/NeuralOperators, JAX PDEquinox/Jinns and XLB test paths skipped on this newly provisioned combined worker (not claimed re-executed). Earlier exact source-head isolated native numerical evidence is retained in each PR. Existing public solve test exercised actual CPU tensor derivatives, raw physical PDE/BC residuals and training telemetry. No thresholds relaxed; uncertainty/physical checks remain evidence distinct from optimizer status.

Commands (PYTHONPATH=src, OMP_NUM_THREADS=1, MKL_NUM_THREADS=1):

```
python -m pytest -q tests/test_native_pinn_conditioning.py tests/test_frontier_lux_affine.py tests/test_frontier_native_sciml.py tests/test_frontier_lux_nonlinear.py tests/test_frontier_xlb_channel.py tests/test_neuraloperators_darcy_native.py tests/test_intent_request_integrity.py tests/test_intent_study.py tests/test_straight_water_pipe_sweep.py tests/test_intent_civil_adequacy.py tests/test_intent_field_surrogate.py
python -m pytest -q tests/test_solve_unknown_options.py tests/test_solve_pde_box_boundary.py tests/test_intent_science.py tests/test_study_intent_1161.py
```

All cases in this change are civilian manufacturing/thermal/flow research. No PyPI release, external solver deployment or industrial experimental qualification is implied. New optional worker runtime libraries remain explicit prerequisites. Full Core test suite and independent experimental qualification are not asserted.
