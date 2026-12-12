# A shape code: geometry as a short vector, and its density as an out-of-distribution score

A surrogate conditioned on geometry needs geometry as numbers. There are two obvious ways to get them, and they
are not the same thing:

* keep the **design parameters** the body was built from -- six numbers for the 2-D car body of
  [`pinneapple_design.geometry.gen.car2d`](../api/pinneapple_design/index.md), which exist only while
  somebody still has the design script;
* keep a **shape code** -- the body's own signed-distance field on a fixed lattice, compressed by POD to the
  same six numbers. It works for any body that arrives as an outline or a silhouette, which is what most real
  geometry does.

This page states what the code was measured to cost, on the 76 lattice-Boltzmann runs under
`lab/runs/car_lbm/`, and whether the *density of those codes* is a usable answer to "is this body even the kind
of shape this model was built for?".

**The published numbers, all from one command:** the shape code's drag error is **0.0209 Cd** against
**0.0185 Cd** for the parameters -- 13 % worse as a point estimate, with a 95 % interval on the paired
difference of **[−0.0009, +0.0056] Cd** that contains zero. The latent OOD score separates NACA sections at
**AUC 1.000** and superellipse sections at **0.9997** [0.9986, 1.0]; the shape-descriptor guardrail that
already existed separates both at **1.000**. Six numbers reproduce the body's occupancy at a mean **IoU
0.986**.

```bash
python -m benchmarks.geometry_latent.run          # every number here, about 1-2 minutes on one CPU
python -m benchmarks.geometry_latent.run --quick  # the test budget, under a minute
```

Result file: `benchmarks/_out/geometry_latent/comparison.json`. The full write-up, with each number's field in
that file, is [`benchmarks/geometry_latent/RESULTS.md`](../../benchmarks/geometry_latent/RESULTS.md). The tests
that keep this page honest are `tests/test_geometry_latent.py`: the round trip of the encoder, the watertightness
of the extruded prism against its analytic surface, the two surrogates on one code path, the latent score on a
trivially separable case, and the AUC against a case computed by hand.

## The three pieces

**[`pinneapple_design.geometry.shape_code`](../api/pinneapple_design/index.md)** holds the representation:

* `SilhouetteGrid` is the fixed frame -- 78 x 30 cells at 64 cells per car length, x from the nose, y from the
  road, the same convention `CarProfile` uses. It rasterises *any* closed polygon to an occupancy mask and a
  signed-distance field, so the car is not special;
* `ShapeCodeEncoder` is POD of the flattened field, via `pinneapple_analysis.linalg.pod`, with `fit`, `encode`,
  `decode`, and its own price measured: `reconstruction_error` (relative L2 of the field) and `mask_iou` (is it
  the same body?), against the contracts the package states -- `RECONSTRUCTION_TOLERANCE` 0.10 and
  `MASK_IOU_TOLERANCE` 0.90, both met with margin. POD rather than a convolutional autoencoder for a measurement
  reason: it is deterministic, so a fold-to-fold difference cannot come from encoder initialisation, and on 76
  shapes an autoencoder has more parameters than it has shapes;
* `prism_mesh` extrudes a silhouette into a closed triangle mesh (ear-clipped caps, checked against the polygon's
  shoelace area), which is what lets a *mesh-based* geometric check see the identical body.

**[`pinneapple_analysis.verification.latent_geometry_ood`](../api/pinneapple_analysis/index.md)** holds the
score: `LatentGeometryOODGuardrail` fits a full-covariance Gaussian (or a Gaussian KDE) on the reference codes and
answers with a p-value in `[0, 1]`, 1.0 = as typical as the reference shapes. It takes the same `warn_p` /
`reject_p` thresholds, the same `fit` / `query` rhythm and the same `"OK"` / `"WARN"` / `"REJECT"` strings as
`pinneapple_analysis.verification.geometry_ood_guardrail.GeometryOODGuardrail`, so a caller can put either behind
the same interface; `compare_ood_scores` scores both on the same reference shapes, the same held-out shapes and
the same foreign set.

```python
import numpy as np
from pinneapple_design.geometry.gen.car2d import CarProfile, sample_designs
from pinneapple_design.geometry.shape_code import DEFAULT_GRID, ShapeCodeEncoder
from pinneapple_analysis.verification.latent_geometry_ood import LatentGeometryOODGuardrail

sdfs = np.stack([DEFAULT_GRID.sdf(CarProfile(**d).outline()) for d in sample_designs(40, seed=0)])
code = ShapeCodeEncoder(n_components=6).fit(sdfs).encode(sdfs[0])      # (6,) -- geometry as six numbers
guard = LatentGeometryOODGuardrail(n_components=6).fit(sdfs)
print(guard.query(sdfs[0]).source_summary)                              # a p-value and the code behind it
```

## What was measured, on what

* **Target**: `Cd` of the 2-D Ahmed-type car body from the `car_lbm` experiment -- momentum exchange in a D2Q9
  lattice-Boltzmann tunnel, moving road, Smagorinsky LES, Re 500, 8 000 steps. A solver, not a wind tunnel:
  every error here is an error against that solver.
* **Samples**: 76 runs, **all 76 usable** (each has six finite parameters and a finite positive `Cd`;
  `Cd` mean 1.5527, sd 0.1188, range 1.29897–1.73893). None was dropped, and the loader reports any that would
  have been, with the reason.
* **Split**: 5-fold x 5 repeats, seed 0, **15 or 16 shapes held out per fold**, every shape held out 5 times.
  The same folds are used by the parametric surrogate, the shape-code surrogate, and both OOD scorers. The code
  itself is refitted inside each fold on the training shapes only.
* **Model**: one ridge regression, `alpha = 1e-2` scaled by the row count, on z-scored inputs using the training
  fold's statistics. The same estimator and penalty for both inputs -- the comparison is about the
  representation, so nothing else may differ.
* **Foreign families**: 96 NACA 4-digit sections (declared before any score was computed) and 96 Lamé
  superellipse sections at the car's own ground clearance and height (added because the first set saturated both
  scores at AUC 1.0, so it could not rank the two scores).

## What the numbers say

| | Design parameters | Shape code (6) |
| --- | ---: | ---: |
| Drag MAE, pooled over 76 shapes | **0.018505 Cd** | 0.020916 Cd |
| Drag R², pooled | **0.9563** | 0.9455 |
| Drag MAE per fold (min – max) | 0.0138 – 0.0256 | 0.0144 – 0.0295 |

| Geometric OOD (AUC, pooled over 76 cars against 96 foreign bodies) | Latent density | Shape-descriptor guardrail |
| --- | ---: | ---: |
| NACA sections | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] |
| Lamé superellipse sections | 0.9997 [0.9986, 1.0000] | 1.0000 [1.0000, 1.0000] |

**What a shape code buys, then, is not accuracy.** It costs 13 % on the point estimate and the interval on the
difference contains zero, so the honest statement is that it is a *re-parameterisation and not an improvement* --
which is what it must be, since the code is computed from the same six numbers. What it buys is that the six
numbers no longer have to exist: a body that arrives as an outline, a silhouette or a CAD section can be encoded
on the same lattice, and the drag relationship survives the trip. The code-length sweep in
`benchmarks/geometry_latent/RESULTS.md` says the price is a code shorter than six components: at two and four the
difference is outside the interval, and from six upwards it is not distinguishable from zero in either
direction.

**The latent density is a usable OOD score but not a better one.** Both scorers reach AUC 1.0 on the NACA set --
which says nothing, because that set is far away and the descriptor guardrail gets there by *saturating*: for
every one of the 2 400 foreign bodies per family (96 bodies x 25 folds) its p-value underflows to exactly 0.0.
The latent p-value stays informative (median 1.1e-21 on the NACA set, 2.1e-06 on the harder one, and its worst
foreign body still scores 0.015), which is what a caller deciding *how* unusual a body is needs. On the harder
superellipse set the descriptor guardrail is marginally ahead (AUC 1.0000 against 0.9997, paired difference
−0.00044 with an interval that excludes zero) -- a real but operationally irrelevant margin.

## What this does not support

* **It is not a validation.** One 2-D Boltzmann solver at one resolution; nothing here is compared with
  experiment, and `pinneapple_catalog` marks nothing here validated. These are surrogate errors against a
  solver, and an OOD score is a statement about distance from a reference set, not about correctness.
* **76 shapes is small.** A fold holds out 15–16 bodies, and the per-fold spread of the parametric residual
  (0.0138–0.0256 Cd) is the same order as the difference between the two representations -- which is why the
  difference is reported with an interval and not as a verdict, and why no single MAE appears without its
  spread or interval anywhere on this page.
* **The shape code cannot beat the parameters on this family.** Any measured advantage would be a property of
  the estimator, not of the representation. The interesting case -- a body with no parametric description, where
  only the code is available -- is not measured here.
* **Two hand-picked foreign families, both formula-generated.** Both are produced by generators in this
  repository; real out-of-distribution geometry (a van, a motorbike, a badly exported CAD part) is not
  represented. Because both sets saturate, the AUCs are an upper bound on what either score would show at a
  realistic distance.
* **The 3-D half of the issue was not attempted.** It needs a shape dataset and GPU training, and this machine
  has no CUDA. Only the 2-D `car2d` half is measured.
* **The 0.1-length prism thickness is a modelling choice.** It is identical for every body of both families, so
  it cannot separate them, but the descriptor guardrail's absolute p-values do depend on it.
