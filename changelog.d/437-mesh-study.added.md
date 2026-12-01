- **Every mesh-based result can carry its own grid convergence index** (#437). `pinneapple_lab.mesh_study` runs one
  case across three systematically refined meshes of its own solver and records, per quantity, Roache's index and
  Celik's observed order as a `kind="uncertainty"` check, which is what the trust card's uncertainty stage reads;
  `pinneapple_analysis.verification.mesh_family` holds the computation, so a solver helper can use it without the lab.
  The solid-mechanics experiment now takes a `mesh_study` flag (measured: the cantilever's peak von Mises carries a
  3.9 % band, observed order 1.18), and `ExternalFlow.mesh_study` and `InternalFlow.mesh_study` run the same family
  over a `cells_per_length` ladder or a cross-section/axial refinement and return the bands with the case.
