- **`pinneapple_industrial.multiobjective`** (`pp.industrial.design_front`): multiobjective design on the same
  preset — concept / MVP (#1840). Tube count (integer), TEMA standard tube length, baffle ratio and cooling-water
  flow searched with the library's NSGA-II for the Pareto front of heat duty (performance), tube outside area
  (capital-cost proxy) and tube-side pumping power (energy), with safety and model validity as constraints (velocity
  window, pressure drop, LMTD factor, correlation ranges). The evaluator is the preset's rating, never a surrogate
  or a mock: every front point is a measured design, the whole history of ratings travels with the result, the same
  seed reproduces the same front exactly and the picks (cheapest to run, smallest, highest duty, knee of the front)
  are re-solved by `Preset.run` with its decision and trust report; `plot_front` writes the front as a PNG. No
  speedup is claimed and none is implied — the rating is a closed-form model of about ten milliseconds. Labelled MVP
  with `validated=False`: nothing here is validated against a built exchanger or a quotation.
