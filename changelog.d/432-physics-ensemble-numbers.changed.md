- **The five-family ensemble writes what it measured, and the lab imports its own two claims** (#432).
  `examples/physics_ensemble/five_model_families_gif.py` now seeds the five networks and writes
  `five_model_families.summary.json` beside the GIF it already drew: the per-regime error of every family and of the
  ensemble, the model chosen at the end of each regime, and the two checks the example's test makes — the ensemble
  beats the best single model in hindsight by a factor of 0.6, and at most one family may lose the regime it was
  trained on. `repo_results` gains `physics_ensemble`, which imports those thresholds as written (0.33 measured
  against 0.6, and no family lost its regime) rather than setting new ones. The other two GIFs in
  `docs/assets/physics_ensemble` come from separate scripts that record no numbers yet and are not part of this case.
