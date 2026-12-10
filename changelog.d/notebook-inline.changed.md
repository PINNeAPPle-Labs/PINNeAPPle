- The Colab notebook on training a surrogate (`notebooks/colab/08_surrogate_from_simulations.ipynb`) no longer calls the
  demonstration script: every step is a cell with the public API — `OpenDatasetSpec.load(...).manifest()` for the
  description, `spec.build()` for the cases, `resolve_architectures(...)` for the rows this dataset needs,
  `run_experiment(...)` for the budgeted training, `result["trials"]` for the error per unseen geometry and
  `predictions.npz` for the gates — plus a CSV section that loads a second folder as another `OpenDatasetSpec` and
  trains on it, so the format is the only thing that changes.
