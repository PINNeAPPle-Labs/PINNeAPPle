- Uncertainty quantification as one framework for every learned model (`pinneapple_analysis.uncertainty.UQFramework`):
  epistemic methods (ensemble, MC dropout, GP), a heteroscedastic variance head, split conformal, one-parameter
  recalibration, the applicability gate, Monte Carlo propagation with the model's own calibrated width inside the
  margin, and a measured cost per method. `assess` reports coverage (with its exact binomial lower bound), ECE, PIT,
  NLL, sharpness, the reliability of the width against the error and the domain gate, and decides accept / reject
  against the criteria the caller states; `gate_from_assessment` (`pinneapple_veriphysics.uncertainty_gate`) turns
  that record into the checks, the uncertainty evidence, the applicability facts and the scope of use a validation
  case decides with. Benchmarks of calibration, coverage, cost and verdict faithfulness on a PINN, a neural operator
  and a tabular surrogate in `benchmarks/uq_framework.py`.
