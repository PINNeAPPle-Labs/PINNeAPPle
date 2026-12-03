# NIST AMB2018-02: 3D thermal-only finite-volume enthalpy control

[Zhu et al.](https://doi.org/10.1007/s00466-020-01952-9) ·
[NIST CBM length data](https://www.nist.gov/ambench/chal-amb2018-02-mp-length)

![NIST CBM melt-pool lengths, two finite-volume meshes and the modeled Case C section](figures/nist-amb2018-enthalpy-control.png)

**The phase-change model did not rescue the near-beam temperature.** It
lowered the modeled surface peaks relative to the [constant-property
control](RESULTS_CONDUCTION.md), but they remain nonphysical. The finer grid
also did not improve the held-out length error for either condition over
that simpler comparator. Do not use this field as a temperature/flow
surrogate reference or treat this run as reproduction of the paper’s PINN.

| Case | Role | NIST mean ± SD (µm) | 24 µm cells (µm) | 16 µm cells (µm) | Fine-grid error |
| --- | --- | ---: | ---: | ---: | ---: |
| A | Held out | 659 ± 21 | 626.51 | 625.91 | −33.09 µm (−5.02%) |
| B | Calibration only | 782 ± 21 | 782.00 | 782.00 | fitted |
| C | Held out | 754 ± 46 | 752.74 | 760.29 | +6.29 µm (+0.83%) |

## Model and checks

- Explicit conservative finite volume in a beam-fixed frame, on a half-domain
  with lateral symmetry. Enthalpy advects past the beam; diffusion uses
  face-averaged conductivity. The temperature-to-enthalpy relation uses
  the paper’s heat capacities and a 290 kJ/kg latent-heat interval between
  solidus and liquidus. It has no liquid-flow solver, free surface, recoil,
  radiation, or evaporative losses. Gaussian surface flux is integrated
  over each top cell. Bottom, far lateral and upstream boundaries are held
  at ambient, and the downstream boundary permits enthalpy outflow.
- Fit absorption independently on **B only** for each grid (0.44871 and
  0.44516), then freeze it for A and C. Fine-grid background and gradient
  behavior do not constitute an independent experiment for Case B.
- Discrete energy closure passed (residual below 6e-11 W in the modeled
  half-domain); the final storage term was under 2e-8 of absorbed power.
  Held-out lengths changed by at most 7.55 µm between the two tested
  resolutions. This checks a refinement pair, not asymptotic convergence.
- The applicability check failed: the fine-grid reconstructed surface
  peak ranges from 10.6 to 12.0 kK. Even the hottest cell centers give
  5.9–7.6 kK, so it is not just a surface reconstruction problem.
  The figure caps display colors at 2000 K; outputs are not clipped.
  The 3500 K check is a diagnostic rejection ceiling, not a measured
  alloy property. See [the sealed VeriPhysics evidence](enthalpy_control_results.json).

Three regression tests passed: phase-edge inversion, ambient preservation
without heating, and source normalization plus transient discrete energy closure.
The next scientifically distinct step is to locate original supervised
snapshots or regenerate comparably resolved thermal-fluid reference fields
rather than tuning the conduction model against A and C. This requires a
separately scoped run and validation of temperature, cooling and melt flow.
The paper item remains open.

```bash
# CPU; NumPy, SciPy, Matplotlib and Numba
NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python benchmarks/industrial/zhu_am_bench_2018/enthalpy_control.py --out /tmp/zhu-enthalpy
NUMBA_NUM_THREADS=1 PYTHONPATH=. python benchmarks/industrial/zhu_am_bench_2018/test_enthalpy_control.py
```
