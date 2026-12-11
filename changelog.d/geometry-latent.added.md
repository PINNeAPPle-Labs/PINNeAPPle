- **Added:** a shape code for 2-D bodies and its density as a geometry out-of-distribution score (#637).
  `pinneapple_design.geometry.shape_code` rasterises any closed outline onto a fixed lattice and compresses the
  signed-distance field to a few numbers by POD (`ShapeCodeEncoder`, with its round-trip error and occupancy IoU
  measured on the shape itself), extrudes the same body to a closed mesh (`prism_mesh`), and trains a parametric
  and a shape-code drag surrogate through one ridge regression on identical repeated folds.
  `pinneapple_analysis.verification.latent_geometry_ood.LatentGeometryOODGuardrail` exposes the code's Mahalanobis
  (or KDE) p-value with the same `fit`/`query`/`score` interface and the same `warn_p`/`reject_p` thresholds as
  `GeometryOODGuardrail`, so a caller can use either. Measured on the 76 `car_lbm` runs: the shape code costs
  0.0024 Cd of mean absolute error (95 % interval −0.0009 to +0.0056, i.e. not distinguishable from the design
  parameters), and the latent score separates two foreign families at AUC 1.0000 and 0.9997 against the existing
  guardrail's 1.0000 on the same split. `python -m benchmarks.geometry_latent.run`; guide at
  `docs/guides/geometry_latent_codes.md`.
