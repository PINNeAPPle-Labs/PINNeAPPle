# Lorenz-63 independent trajectory forecast audit

This independent numerical benchmark preserves the existing forecasting and data APIs (`lorenz63_noise0.01`, `lorenz63_noise0.1`, `lorenz63_noise0.3`, and `dataset_case:lorenz63`). The prior forecasting study uses a time split on a long series; here whole initial-condition trajectories are disjoint. It is a textbook dimensionless dynamical-system experiment, not physical observation, weather forecasting, control or deployment validation.

From a repository checkout with the library and PyTorch/NumPy/SciPy/Matplotlib installed:

```sh
cd benchmarks/academic/lorenz63_trajectory_holdout
python run.py --out evidence --generate-only
python run.py --out evidence --fit-existing
python -m pytest test_run.py -q
```

Twenty independent seeded initial conditions, separately integrated burn-in, 601 samples at dt=.05, DOP853 rtol=2e-12 atol=2e-13. Twelve train, four dev, four locked trajectories; all three observation-noise conditions share their group assignment and never cross splits. Gaussian observations use clean train-only per-variable scales; input contains eight observations at or before forecast origin and a known noise-level label, targets are clean future states at offsets 1/4/10/20/40. A controlled latent-state target is possible only in synthetic data; no forecast of irreducible future measurement noise is claimed. Group overlap is tested. 9,972/3,324/3,324 windows, not independent replicates.

Independent short-interval RK4 comparison against DOP853 gives relative L2 errors .0080672, .00038215, .000019637, .0000011472 on four time-step levels; refinement orders 4.400, 4.282, 4.097. Exact equilibrium RHS norm 1.42e-14, numerical DOP853 equilibrium deviation 2.085e-9. The initial strict 1e-10 test failed: this finding is retained as a failed gate; an independent RK4 exact equilibrium regression and zero equilibrium check pass. Long chaotic trajectories are not expected to agree pointwise across arbitrary integrators; no such claim is made.

## Fixed campaign

Torch CPU 2.16, seed 9231, 6,799 parameters, GELU MLP 25→64→64→15, 80 fixed AdamW epochs. Train-only normalization and ridge (lambda 1); persistence uses last observed state. No held-out selection. Dev-only empirical 90% marginal intervals use per-output absolute-error quantiles; correlated windows and repeated noise conditions do not justify exchangeability or a formal conformal-coverage guarantee.

| Noise / horizon (dimensionless time) | Network relative L2 | Train ridge | Persistence | Empirical locked marginal coverage |
|---|---:|---:|---:|---:|
| .01 / .05 | .02827 | .11418 | .20002 | .9260 |
| .01 / 2.0 | .45813 | .51125 | .79938 | .8929 |
| .1 / .05 | .04051 | .12833 | .20767 | .9034 |
| .1 / 2.0 | .46074 | .51189 | .80013 | .8941 |
| .3 / .05 | .08952 | .20705 | .25418 | .8881 |
| .3 / 2.0 | .47458 | .51266 | .81885 | .8968 |

VeriPhysics gate records: **REJECT**; 35 passed, 11 failed (10 of 15 local accuracy checks .1, plus strict native equilibrium check), 2 not run (continuous equation residual and physical validation). All 15 network forecasts improve the train-only ridge but only short-horizon accuracy meets the local .1 gate. Full report contains every noise/horizon group's RMSE, uncertainty width and coverage and group-level error. Numerical evidence is not physical validation.

Frozen trajectory dataset SHA-256 `f8d109896f3eb21762b66c96bd1501714810d47d7ad1b97bd1bde890d6ee16c1`; checkpoint SHA-256 `3c909d85073d8b0a03e67c8455c0ba5667d8a90930c5b6c40362beb9dd85927d`; report SHA-256 `b371132234f0e8eb1f58fbb7d01cfb5ac2dfb8c4e64d84192cbd7ee21b90ec35`. Reproduction archives retain raw path/time/observed/clean states, source initial conditions, train normalization, model weights, loss curve, locked predictions, visualization and content hashes. A fit-existing run checks frozen data hashes and refuses overwriting an existing checkpoint. Two focused tests passed, Ruff clean. No geometry/CAD is applicable. Generated mathematical dataset and code Apache-2.0.
