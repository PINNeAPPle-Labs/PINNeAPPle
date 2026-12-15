- `pinneapple_neural.case_surrogate` (#562): the pipe the library was missing — a folder of CFD cases becomes a dataset
  (a face-centre surface quadrature of `cp` with normals and areas, plus a sampled volume), the dataset trains a
  Transolver (or PointNet, or the reference operator framework's DoMINO through `lpm_stages.training`), the model predicts the surface field
  of a body it never saw, the field is integrated into Cd/Cl, and the run writes `report.json` + `report.md` carrying
  the licence, the attribution, the training budget and what the run does not establish. Two layouts read the same
  record: `run_<i>/boundary_<i>.vtp` (the published automotive datasets, through `pinneapple_data.ashton`) and a folder
  of OpenFOAM case directories (`constant/polyMesh`, the latest time, the `wall` patches). `benchmarks/ahmedml_cd.py`
  is the #562 acceptance run: it reports the held-out Cd error against the coefficient each AhmedML case publishes and
  puts the design-space mean beside the paper's reference body; the dataset is CC-BY-SA 4.0 and is not downloaded by
  anything here.
- `pinneapple_physics.pinn_solver.domino` (#562): `DoMINO` was the wrong name for a domain-decomposition PINN — the GPU vendor's
  DoMINO is the reference operator framework's 3-D geometry-decomposing operator, reached here through `pinneapple_data.ashton.
  physicsnemo_models` and `pinneapple_neural.lpm_stages.training.DoMINOMember`. The class is
  `DomainDecompositionPINN`; `DoMINO` stays as a deprecated subclass that warns on construction.
