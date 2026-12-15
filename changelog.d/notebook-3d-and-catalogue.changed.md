- **Notebook 08 draws the field in 3-D.** The prediction is a point cloud with values, so the notebook triangulates it
  and shows the pressure as a relief — simulation, surrogate and the difference, on one colour scale — and then puts the
  same two surfaces in the interactive viewer the aircraft and CFD cases use: one self-contained HTML page with three.js
  vendored, opened inline in Colab and from disk anywhere else. `Scene` + `Surface.fields` + `pp.viz.web_viewer`, with a
  field name shared across surfaces taking one colour range, which is what makes the comparison honest.
- **Notebook 08 picks its architectures from the catalogue.** The list is filtered by `available`, measured by building
  each row, so a missing optional package no longer ends the run with a table of one row and a failed seed: the row is
  skipped and the reason is printed. The default study is the library's own `transolver`, `pointnet` and `edgeconv`, plus
  `geotransolver` when the the reference operator framework bridge is installed — four rows, 73 s on a laptop CPU.
