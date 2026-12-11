- **`pinneapple_industrial.process`** (`pp.industrial.optimize_process`): constrained process optimisation on a
  library model — concept / MVP (#1836). The plant is the `shell_tube_cooler` preset (epsilon-NTU rating, Kern and
  Gnielinski coefficients, TEMA fouling, the source of every input); `ProcessSpec` states the return-temperature
  spec, the baseline flow and the search, and `Envelope` the operating band with the unit and source of every limit.
  `optimize_process()` measures the baseline, scans the whole envelope as an independent benchmark, runs the
  library's `scipy-slsqp` design study with six hard constraints (return temperature, tube-velocity window, pressure
  drop, LMTD factor, and the Gnielinski and Kern ranges as validity limits), rejects what it cannot make feasible
  with the measured reason, records the Pareto front of the feasible operating points, states the uncertainty it
  measured (grid bracket, supply temperature 27-33 degC, twice the TEMA fouling) and re-runs the winner through
  `Preset.run`, keeping that run's decision and trust report. On the shipped scenario it moves from the 45 kg/s
  baseline (2200 W of tube-side pumping, return 35.82 degC) to 41.23 kg/s (1717 W, return 36.00 degC): **22.0 % less
  pumping power** with every constraint satisfied, the temperature spec active and the preset's own decision OK; a
  34 degC spec is rejected with the measurement that makes it impossible. Labelled MVP with `validated=False`:
  nothing here is validated against plant data.
