# Solidification in graphite: §4.1 methodological replication

[Zhu et al., 2021, §4.1 and Figs. 3–5](https://doi.org/10.1007/s00466-020-01952-9)

![Predicted temperature at 10 s and position of the solid–liquid front from 5 to 10 s versus the published analytic reference](figures/zhu-solidification-1d.png)

This is a data-free PINNeAPPle PINN for the paper's aluminum/graphite case and
material properties, not the authors' space–time network. We enforce the
similarity structure, using the scaled coordinate x/(0.01 sqrt(t)).
Three PINNeAPPle ModifiedMLP fields cover graphite, solid aluminum, and
liquid aluminum. Endpoint and interface temperatures are imposed exactly,
while the contact temperature and location of the phase boundary are learned
from residuals. The objective includes heat diffusion in each region,
heat-flux continuity at graphite/aluminum contact, and latent-heat balance
at the moving solid/liquid interface. No temperature or front-position
labels were used for fitting. The analytic profile is used only for evaluation.

| Seed | Front at 10 s (mm) | Field RMSE (K) | Maximum field error (K) |
| --- | ---: | ---: | ---: |
| 42 | 22.4388 | 0.0080 | 0.0236 |
| 43 | 22.4355 | 0.0068 | 0.0259 |
| 44 | 22.4383 | 0.0042 | 0.0119 |

The independent analytic similarity root predicts **22.4373 mm** at 10 s.
Its coefficient is 0.007095290 m/sqrt(s), compared with 0.007095 m/sqrt(s)
in the rounded printed expression. The worst relative front error across the
three seeds is **0.0082%**. The field errors are computed over 1501 equally
spaced similarity coordinates, not the paper's FEM resolution sweep.
All four VeriPhysics evidence checks passed: front location, temperature,
PDE residual on additional points, and flux/latent-heat balance. See
[the measured JSON and sealed check records](solidification_1d_results.json).
Training took roughly 15–16 seconds per seed on a single AMD EPYC CPU thread.
No claim of speedup over FEM is made.

## Reference audit and 3D limit

The authors' public pinned repository contains only the 1D code and a
[file named thermal_fine.mat](https://github.com/QimingZhu1992/PINN-AM/blob/25776531a1817a17091cdefac03931a60d8c5ea9/1D/dat/thermal_fine.mat).
On the full 401 × 201 grid its values match the equations printed in the
paper to about 1.7e-13 K. It is therefore not counted as an independent
numerical validation dataset. No 3D FEM training-field release was located.

The NIST 3D melt-pool arm remains open. Its measured lengths are available
for the commercial build machine, but its measurements are not the 3D
temperature/velocity snapshots used to train the article's model.
This 1D result does not validate 3D melt-pool flow, geometry, or cooling rate.

## Reproduce

From the repository root in a PINNeAPPle environment with CPU PyTorch:

```bash
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. python benchmarks/industrial/zhu_am_bench_2018/solidification_1d.py --out /tmp/zhu-1d
PYTHONPATH=. python benchmarks/industrial/zhu_am_bench_2018/test_solidification_1d.py
```
