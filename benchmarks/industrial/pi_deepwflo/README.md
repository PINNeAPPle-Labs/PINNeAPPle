# PI-DeepWFLO: independent PINNeAPPle wind-field baseline

[Hasanpoor Yamchi et al. (2025)](https://doi.org/10.1016/j.egyai.2025.100553) ·
[Public data deposit](https://doi.org/10.5281/zenodo.15809637) ·
[Tracking issue](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/3150)

![Velocity CFD reference, PINNeAPPle prediction and absolute error at the first held-out layout](figures/pi-deepwflo-fno-cfd-comparison.png)

Original CFD data by **Saeede Hasanpoor Yamchi** from PI-DeepWFLO v1.0
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The figure
shows block-averaged and replotted original fields and new model predictions.
The archive itself is not redistributed. Version check: `data.zip`, 2,469,905,451 bytes;
deposit MD5 `900da246e80cdb1a13a0ed3d3a50c59b`. Only the needed byte ranges
were fetched; each extracted ZIP member passed its own CRC, and its bytes
contribute to the hash recorded in the results. The whole-archive MD5 was
not recomputed.

## Protocol

- All 128 cropped cases in the archive's `speed_15.0_*` subset. The archive
  name does **not** imply a 15 m/s CFD inlet; the uniform upstream boundary
  values vary from 2.54 to 14.99 m/s. That boundary value is supplied as an
  input and for normalization. Interior test velocities are never supplied
  to the model.
- Block-average native 400×400 velocity fields to 50×50. Rasterize the
  provided turbine positions on the same grid. Array columns are streamwise
  and the rotor coordinates align with the downstream deficits.
- Lock an exact-layout grouped 96/16/16 train/validation/test partition.
  Stable ranking uses only the unique layout fingerprint. Seed 42, one
  32-epoch run of the library FNO2d. Use validation to select a checkpoint.
  Compare with uniform inlet and the training mean field.
- Define wake cells before evaluation as CFD streamwise velocity at least
  10% below the supplied inlet. Report RMSE there separately so the nearly
  uniform parts of the plane cannot hide wake errors. The map uses the
  smallest ID in test, not the best-looking case.

## Executed outcome

| Method | Streamwise RMSE (m/s) | Wake-only RMSE (m/s) | Crosswind RMSE (m/s) | Streamwise deficit R² |
|---|---:|---:|---:|---:|
| Uniform inlet | 0.637 | 1.686 | 0.238 | −0.395 |
| Training mean | 0.491 | 1.236 | 0.227 | 0.171 |
| PINNeAPPle FNO | 0.308 | 0.683 | 0.202 | 0.674 |

Wake cells are 10.1% of the tested area (pixel-weighted). FNO reduces wake
RMSE by about 45% versus the training mean, but the figure shows smoothed
near-rotor deficits and localized errors. The report also contains the raw
velocity R²; the uniform inlet already reaches 0.950 on that metric because
cases have different inlet speeds. Deficit R² and wake-only errors are
more informative for the effect we want to model.

See [metrics, case IDs and VeriPhysics evidence](wind_fno_results.json).
Three regression tests passed. The planar centered-difference mismatch in
the JSON is a grid diagnostic in m/s, without division by spacing. It is not
the 3D continuity residual. This comparison does not establish a speedup
against CFD, a physical sign-off, or the paper's AEP accuracy.

## What remains to reproduce the paper

The linked [public code repository](https://github.com/Saeede994/PI-DeepWFLO/tree/919289c97668171368f7b364ce35146c700fa1ca)
contains only a README. The ZIP central directory contains only NumPy
arrays and PNGs, not training source or a split manifest. This is a
single-seed independent baseline on a coarsened grid, not a reconstruction
of the paper's hierarchical encoder–decoder, mass/momentum loss, exact
split, grid resolution, multi-seed result, or AEP ranking. Keep the paper
item open. Next verify the power-curve/rotor-sampling protocol and the
field preprocessing before making an AEP or paper-to-paper comparison.

## Reproduce

```bash
python benchmarks/industrial/pi_deepwflo/fetch_zenodo.py /tmp/pi-deepwflo
OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. python benchmarks/industrial/pi_deepwflo/run_fno.py /tmp/pi-deepwflo --out /tmp/pi-deepwflo-results
PYTHONPATH=. python benchmarks/industrial/pi_deepwflo/test_protocol.py
```

The [model card](MODEL_CARD.md) describes the trained FNO and links the reload-tested checkpoint.

The frozen checkpoint has a [power-proxy ranking audit](RESULTS_POWER_PROXY.md); it is not AEP.

See [the planar-loss ablation](RESULTS_PLANAR_ABLATION.md) for the matched three-seed test. Its five new model files and their SHA-256 hashes are linked from the result.
