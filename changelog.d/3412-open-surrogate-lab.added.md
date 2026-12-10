- **Field Surrogate Lab** (`apps/field_lab`): the browser face of `pinneapple_arena.fieldbench` — point it at a folder
  carrying a `dataset.json`, check the description, run several architectures under one wall-clock budget, and read the
  leaderboard, the accuracy gate of `pinneapple_veriphysics` per output field, and the `report.md` the run wrote, from
  disk. One run at a time in a background thread; the app reuses `apps/_shared/appkit.py` for login, rate limits and the
  audit trail.
- `pinneapple_arena.fieldbench.presets`: the ten FluidsBench datasets (five open) with their splits, outputs and metric
  note; `score_predictions` scores one case with the benchmark's own reductions.
- `examples/pump_surrogate_demo`: the whole pipeline in one command — a corpus described by `dataset.json` with a DXF per
  geometry, the architectures, the training under a budget, the geometry the model never saw, and the VeriPhysics gates.
  `dataset.example.json` is the template for somebody else's data.
