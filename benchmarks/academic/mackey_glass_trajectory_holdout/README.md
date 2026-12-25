# Mackey-Glass mathematical trajectory holdout

Independent dimensionless delay differential benchmark related to `forecast:mackey_glass_noise0.01`, `forecast:mackey_glass_noise0.1`, and `forecast:mackey_glass_noise0.3`. Original APIs remain unchanged. No biomedical, weather, control, or other operational interpretation. 

Run from this directory in an environment with PINNeAPPle, NumPy, SciPy, PyTorch and Matplotlib:
```sh
python run.py --out evidence --generate-only
python run.py --out evidence --fit-existing
python -m pytest test_run.py -q
```

The legacy parameters are preserved: delay 17, coefficients 0.2 and 0.1, exponent 10, sampling step 3. The reference independently integrates successive delay intervals by dense-output DOP853 (rtol 2e-11, atol 2e-12), using only the known earlier history. Twenty different seeded smooth initial history functions, each integrated through an uninterrupted 510-unit transient and 601 recorded samples. This is distinct from the legacy random discretized initial history and long single-series split. All three noise conditions are replicated within each independent group; noise scales derived only from clean training trajectories. Training/dev/locked 12/4/4 trajectories, respectively 10,332/3,444/3,444 causal windows, not independent observations.

Independent RK4 implementation using previously known linearly interpolated delayed history yields relative L2 .000114396 → .0000285522 → .00000713511 → .00000178359 at steps .5/.25/.125/.0625 in a two-delay interval comparison with DOP853. Observed order 2.0024/2.0006/2.0001 (delay interpolation limits order). Constant-history first-interval analytical relative L2 8.35e-12. Equilibrium 1 exact and 0 regression pass. Short-time numerical convergence does not establish long-time pointwise trajectory convergence in a chaotic system.

## Fixed fit and locked evidence

Exactly 5,381 trainable parameters, GELU MLP 13→64→64→5, fixed 80 AdamW epochs, seed9231, Torch CPU2.16. Inputs are 12 past/current scalar observations (span 33, includes delay) and known noise scenario; clean future-state targets at offsets 1,2,4,8,16. No future observed data enters features. Normalizers and ridge fit are train-only; persistence uses the last observation. Dev-only empirical marginal 90% intervals based on absolute error quantiles; adjacent overlapping windows and repeated noise scenarios are dependent, so not formal independent conformal coverage.

| Noise / forecast time | Network relative L2 | Train ridge | Persistence | Empirical locked marginal coverage |
|---|---:|---:|---:|---:|
| .01 / 3 | .00879 | .05365 | .10150 | .91028 |
| .01 / 48 | .01860 | .14629 | .18484 | .90941 |
| .1 / 3 | .01668 | .05850 | .10398 | .89634 |
| .1 / 48 | .03111 | .14655 | .18583 | .89460 |
| .3 / 3 | .03974 | .08411 | .11977 | .89547 |
| .3 / 48 | .07076 | .15133 | .19799 | .88240 |

All 15 fixed local forecast-accuracy, train-ridge comparison and empirical coverage-shortfall checks pass; plus two native checks. VeriPhysics **REVIEW**, 47 passed, 0 failed, 2 not run (continuous delay-equation residual and empirical physical validation); no physical approval. Coverage range .87718–.91899. Since a nonzero mean makes relative L2 less stringent than fluctuation-normalized error, RMSE divided by clean training standard deviation (.22579724) is also reported here: .03459–.29995 across conditions/horizons. These are descriptive values, not new selected gates. The experiment does not claim accuracy beyond the longest predeclared horizon 48 or actual observations.

Frozen mathematical trajectory SHA-256 `6188d9c5fffb6f2fc4d5d4cf390eb45a87532573037e8a1e6a6cb7a6402b0bde`, checkpoint `0b5e717ee18324b7e6381c22ada7629eb0194c91f85e4187b5fffddc68eb7e87`, report `ac33c1d34756bdc70cf70294b5ad50760a4f1bf551f1bed68efb7d02bfdb65a6`. The preserved data contain analytical history parameters, delay, time, transient, clean states and observed noise replicas. SHA manifest, checkpoint, normalizers, training curve, locked forecasts and plot retained separately. Fit-existing verifies frozen input hashes and refuses overwriting existing weights. Two focused tests passed and Ruff clean. Generated mathematical data and code Apache-2.0; no physical geometry or CAD applies.
