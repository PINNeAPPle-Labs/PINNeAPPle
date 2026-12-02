- **The black-hole run in the lab now records the mass budget** (#431). The `repo_results` import reads the
  simulation's own per-frame mass rate and the lead at which each forecaster first breaks it out of the same result
  file, and reports both as metrics: the faithful port breaks it at +20 GM/c³ in every rollout, the residual one at
  +100 (three of eight rollouts never break it, out of distribution one of eight). R² is imported when the result file
  has the column. `examples/black_hole_weather/README.md` gains a table of every deviation from the paper — data,
  frame spacing, resolution, filters, learning rate, clipping, precision, data volume — with the reason for each, and
  says which of the issue's numbers stay open and why.
