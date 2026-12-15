- `pinneapple_neural.architectures.neural_operators.geotokens`: the geometry-token operator — a mesh-free field
  surrogate that reads a raw point cloud into a small latent of tokens seeded on the shape itself, re-samples the cloud
  at every block, and decodes query points that never attend to one another. Registered as `geotokens` in the operator
  registry and as a row of the field benchmark. An independent implementation of the principles published for
  a commercial physics-AI platform-SMART (arXiv:2601.18707): no code, weights or data from that paper's reference implementation were used.
  Two of its claims are asserted structurally in `tests/pinneapple_neural/test_geotokens.py` — query independence is
  exact, and no parameter is left without a gradient — and one is measured: the voxel scaffold covers a cloud more
  evenly than the uniform draw it replaces.
- `pinneapple_arena.fieldbench.point_operators`: the operator families the field table was missing — FNO (over the
  cloud linearised by a Morton curve), GNO (the library's Galerkin operator, named as such and not relabelled as a
  graph operator) and DeepONet (a descriptor branch, because a cloud has no fixed sensor set). Each row's note states
  the compromise its bridge makes, so a leaderboard cannot be read as a claim it does not support.
- `pinneapple_arena.fieldbench.physics_corpus`: three physics families whose ground truth is a closed-form solution —
  a Joukowski airfoil in potential flow, conduction in a plate, conduction from three line sources — generated here so
  a run repeats bit for bit. The split holds whole geometries out and keeps one operating condition out of training,
  so interpolation and extrapolation are scored apart. Each identity that makes the reference usable is a test:
  tangency on the wall to 1e-10, zero net flux through a closed contour, the flux around a line source equal to its
  strength, the plate's three Dirichlet walls exact, and both conduction fields' discrete Laplacian falling as `h**2`.
- `benchmarks/geotokens_study.py` and `docs/guides/geotokens.md`: the study that puts the operator against the
  library on all three families under one wall-clock budget per model and seed, scores every row three ways (held-out
  geometry, held-out condition, a fresh analytic lattice), runs the ablations of its four design choices, and asks
  VeriPhysics' model-side gates of this operator — boundary and residual included on the `slab` family, where
  the solution can be written into a structured bundle and those gates can be asked at all — with the family's
  leaderboard winner measured alongside as a control, so a failed gate is not read as a property of the
  architecture when the budget and the family would fail any row.
- `docs/guides/geotokens_results.md`: the study's own record, rendered from the run's JSON
  (`benchmarks/_out/geotokens_study.json`) rather than retyped, and the operator's guide with the reading of it —
  first of eight on the airfoil family, fourth on the plate, sixth on the line sources, and the one row that
  improves when the field is asked for on a discretisation it never trained on.
