# Measured result: 76 car runs, two input representations, two geometric OOD scores

Regenerate with one command; every number below is a field of the file it writes.

```bash
python -m benchmarks.geometry_latent.run          # about 1-2 minutes on one CPU
python -m benchmarks.geometry_latent.run --quick  # the test budget, well under a minute
```

| Field | Where it is in `benchmarks/_out/geometry_latent/comparison.json` |
| --- | --- |
| the drag comparison | `drag_surrogate` |
| the code's own fidelity | `code_fidelity` |
| the drag error against code length | `code_length_sensitivity` |
| both OOD scores, per family | `ood.airfoil`, `ood.bluff` |
| the latent score against code length | `ood_code_length_sensitivity` |
| the samples, the ranges, what was dropped | `dataset` (from `lab/runs/car_lbm/*/inputs/design.json` and `metrics.json`) |

The last full run wrote `"seconds": 59.1` (repeat runs on the same machine have taken 59 s to 115 s, so treat
that field as the cost of the machine at the time) with numpy 2.4.2, Python 3.14.6, one core of an Apple-silicon
laptop.
The OOD half needs `trimesh` (the executable guardrail's curvature proxy), i.e. `pip install "pinneapple[cfd]"`;
the drag half does not.

## What was measured, and on what

* **Target**: `Cd` of the 2-D Ahmed-type car body, measured by momentum exchange in a D2Q9 lattice-Boltzmann
  tunnel with a moving road, Smagorinsky LES, Re 500, 8 000 steps (`car_lbm`). Not a reference value, not
  experimental: a single solver at a single resolution on a single machine, so every error below is an error
  against *that solver*.
* **Samples**: **76** runs, **76 used, 0 dropped** — every one has six finite design parameters and a finite,
  positive `Cd`. `Cd` mean **1.5527**, standard deviation **0.1188**, range **1.29897 – 1.73893**.
* **Split**: 5-fold x 5 repeats, seed 0, **15 or 16 shapes held out per fold**, every shape held out 5 times.
  The same folds are used by both representations and by both OOD scorers.
* **Inputs**: the six design parameters (a `(76, 6)` matrix), or the **6-component POD code** of the body's
  signed-distance field on a fixed 78 x 30 lattice at 64 cells per car length (`nx=78, ny=30,
  length_cells=64.0, x_nose=6.4`). Six components is the declared choice: it is the width of the parametric
  input, so the comparison is not a comparison of dimensionality. The code is refitted **inside each fold** on
  that fold's training shapes only.
* **Model**: one ridge regression, `alpha = 1e-2` scaled by the training-row count, on z-scored inputs, fitted
  with the training fold's own statistics. The same estimator, the same penalty and the same seed for both
  representations; there is no randomness in the fit at all.

## 1. The drag surrogate: the shape code is 13 % worse, and the interval on the difference contains zero

Pooled over the 76 shapes, using each shape's repeat-averaged out-of-fold prediction:

| Input | MAE (Cd) | RMSE (Cd) | R² | MAE / mean Cd |
| --- | ---: | ---: | ---: | ---: |
| Six design parameters | **0.018505** | 0.024666 | **0.956337** | 1.19 % |
| Six-number shape code | 0.020916 | 0.027552 | 0.945525 | 1.35 % |

Per fold (25 folds -- the spread is the honest part of a 76-sample study):

| Input | MAE mean ± sd | MAE min – max | R² mean ± sd |
| --- | ---: | ---: | ---: |
| Design parameters | 0.018833 ± 0.003457 | 0.013814 – 0.025601 | 0.948787 ± 0.026385 |
| Shape code | 0.021450 ± 0.003440 | 0.014385 – 0.029502 | 0.936443 ± 0.031427 |

Paired difference of the per-shape absolute errors (shape code minus parameters), bootstrapped over the 76
shapes with 2 000 draws:

**+0.002411 Cd, 95 % interval [−0.000945, +0.005611]**, i.e. **+13.03 %** of the parametric MAE.

**Reading**: the point estimate is 13 % worse, so the issue's acceptance ("no worse than the parametric
surrogate") is **not met** as a point estimate. The interval contains zero, so the measurement cannot tell the
two apart either; what it can rule out is a difference larger than about +0.0056 Cd (30 % of the parametric
MAE). A shape code is a re-parameterisation of the same six numbers, so it cannot carry more information than
they do — equality is the expected outcome and a clear win would be evidence of an unstable estimate, not of a
better representation.

The gap is not a tuning artefact of the code length — and the sweep is not monotone, which says the
differences are inside the noise:

| Code length | Shape-code MAE (Cd) | Ratio to parametric | 95 % interval on the difference |
| ---: | ---: | ---: | ---: |
| 2 | 0.024067 | 1.301 | [+0.001709, +0.009433] |
| 4 | 0.022570 | 1.220 | [+0.000665, +0.007705] |
| **6 (declared)** | **0.020916** | **1.130** | **[−0.000945, +0.005611]** |
| 8 | 0.020954 | 1.132 | [−0.000899, +0.005760] |
| 10 | 0.017314 | 0.936 | [−0.004256, +0.001925] |
| 12 | 0.017030 | 0.920 | [−0.004435, +0.001648] |
| 16 | 0.017809 | 0.962 | [−0.003697, +0.002366] |

At 2 and 4 components the code is significantly worse (the intervals exclude zero); from 6 upwards it is not,
in either direction.

## 2. What the code keeps of the body

Fitted on all 76 car shapes (this is the encoder's own fidelity, not a held-out measurement — the held-out
version is the fold-by-fold drag error above):

| Components | Variance captured | Relative L2 of the SDF (mean / worst) | Occupancy IoU (mean / worst) |
| ---: | ---: | ---: | ---: |
| 2 | 0.87531 | 0.09667 / 0.18839 | 0.95683 / 0.88948 |
| 4 | 0.94481 | 0.06646 / 0.11526 | 0.97860 / 0.93687 |
| **6** | **0.96349** | **0.05448 / 0.08856** | **0.98567 / 0.95666** |
| 8 | 0.97347 | 0.04662 / 0.06905 | 0.99004 / 0.95853 |
| 10 | 0.97840 | 0.04211 / 0.05669 | 0.99297 / 0.97564 |
| 12 | 0.98195 | 0.03859 / 0.05324 | 0.99451 / 0.98554 |
| 16 | 0.98634 | 0.03361 / 0.04536 | 0.99687 / 0.98662 |

Six numbers reproduce the body's occupancy to a mean IoU of **0.986** (worst car **0.957**) while capturing
96.3 % of the variance of the fields, against the contracts the encoder states (`RECONSTRUCTION_TOLERANCE`
0.10, `MASK_IOU_TOLERANCE` 0.90). The residual is dominated by the half-cell staircasing of a rasterised
distance field, which is why the IoU stays high while the field's relative L2 does not go to zero.

## 3. Geometric OOD: both scores pass, and the shape code does not beat what was already there

Both scorers see the same reference shapes, the same held-out cars and the same foreign set, on the same 25
folds. Anomaly score is `1 - p` for both. Two foreign families:

* **airfoil** — 96 NACA 4-digit sections (t/c 0.06–0.21, camber 0–0.06, camber position 0.2c–0.6c, Latin
  hypercube, seed 0), chord 1, chord line at 0.20 car lengths above the road. **Declared before any score was
  computed.**
* **bluff** — 96 Lamé superellipse sections (exponent 2–6, top 0.34–0.42 car lengths, ground clearance
  0.04–0.12, same seed and size), i.e. bodies at the car's own ground clearance and overall height.
  **Added after the airfoil set saturated both scores at AUC 1.0**, because a saturated comparison cannot say
  which score is better. It is a strictly harder set; it cannot flatter either method.

| Foreign family | Latent density AUC (pooled) | Shape-descriptor guardrail AUC (pooled) |
| --- | ---: | ---: |
| airfoil, 96 bodies | **1.000000** [1.000000, 1.000000] | **1.000000** [1.000000, 1.000000] |
| bluff, 96 bodies | **0.999726** [0.998629, 1.000000] | **1.000000** [1.000000, 1.000000] |

Per fold (25 folds, interval is a bootstrap over folds): the latent score averages **1.0000 ± 0.0000** on the
airfoils and **0.99956** [0.99912, 0.99992] (min 0.99583, max 1.0) on the bluff bodies; the descriptor
guardrail is **1.00000** on every fold of both. Paired difference of the per-fold AUCs on the bluff set:
**−0.000439** [−0.000884, −0.000082], i.e. the descriptor guardrail is ahead by a statistically detectable
but operationally irrelevant margin; on the airfoil set the difference is exactly zero.

**Reading**: the issue's acceptance (**AUC ≥ 0.9 on a different family**) is **met** on both foreign families,
and the latent score is not better than the guardrail that already exists. Two things explain the tie and
neither of them is a defect of the latent score:

1. **Both sets are far away.** An AUC of 1.0 says "nothing is misordered", not "the score is sharp". The
   descriptor guardrail gets there by saturation: for **2 400 / 2 400** foreign bodies of *each* family
   (96 bodies scored by 25 folds) its p-value underflows to **exactly 0.0**
   (`ood.*.shape_descriptors.p_value_scale`), while its in-distribution p-values run from 0.00210 to 1.0. It
   can rank these sets because *every* foreign body is pinned at zero — on a set that came closer it would have
   no resolution left.
2. **The latent p-value keeps its resolution**: its foreign-side medians are 1.07e-21 (airfoil) and
   2.09e-06 (bluff), and its worst foreign body on the harder set still scores 0.01517 — a p-value, not zero.
   That is what the Mahalanobis/chi-square form buys, and it is why it is the right number to expose to a
   caller who has to decide *how* unusual a body is, not just that it is.

The latent score needs a code long enough to see the difference; at 2 components it fails outright:

| Code length | Latent AUC, airfoils | Latent AUC, bluff bodies |
| ---: | ---: | ---: |
| 2 | 0.327988 [0.240813, 0.417085] | 0.800850 [0.727519, 0.868020] |
| 4 | 1.000000 | 0.998218 [0.994380, 1.000000] |
| **6 (declared)** | **1.000000** | **0.999726 [0.998629, 1.000000]** |
| 8 | 1.000000 | 0.999178 [0.996978, 1.000000] |
| 10, 12, 16 | 1.000000 | 0.999726 [0.998766, 1.000000] |

Two components is worse than chance on the airfoils (0.33): a two-mode code cannot see the difference at all,
so the density is fitted to noise. With six components the score is at its ceiling and longer codes add nothing
for this task.

## What this result does not support

* **It is not a validation.** The target is one 2-D lattice-Boltzmann solver at Re 500 and 64 cells per length;
  nothing here was compared against wind-tunnel data, and `pinneapple_catalog` marks nothing here validated.
  Both surrogates are surrogates of the *solver*, not of a car.
* **76 shapes is small.** A held-out fold is 15–16 bodies. The per-fold spread (MAE 0.0138–0.0256 for the
  parameters) is the same order as the difference between the two representations, which is exactly why the
  difference is reported with an interval rather than as a verdict.
* **The shape code cannot be better than the parameters here**, because it is computed *from* them: any
  advantage would be a property of the estimator, not of the representation. What the measurement does support
  is that geometry can be encoded without losing the drag relationship — the useful case is a body for which
  the six parameters do not exist (a hand-drawn outline, a CAD silhouette, a shape from another generator).
* **One foreign pair, chosen by hand.** Two families, both generated by formulas in this repository. Real
  out-of-distribution geometry (a van, a motorbike, a badly exported CAD part) is not represented, and the
  saturation above means these AUCs are an upper bound on what either score would show at a realistic distance.
* **3-D was not attempted.** The issue's second half needs a shape dataset and GPU training; this machine has
  no CUDA and the repository has no such archive, so only the 2-D `car2d` half is measured.
* **The 0.1-length prism thickness is a modelling choice.** It is identical for every body of both families, so
  it cannot separate them, but the descriptor guardrail's absolute p-values do depend on it.
