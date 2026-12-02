- **The NACA 0012 example writes the numbers it used to only draw, and the lab imports them** (#432).
  `examples/benchmark_suite/15_naca0012_aerodynamic_surrogate.py` now seeds the training, times it and writes
  `_out/naca0012/naca0012_summary.json`: the geometry, the surrogate, the training budget, the measured errors against
  the Joukowski closed form (fields and surface Cp) and the checks the study applies to them — the limits were written
  into the script before the run, not chosen after it. The run is `ACCEPT`: 0.004 on `u`, 0.041 on `v`, 0.046 on `Cp`,
  0.140 on the surface curve against a 0.15 limit. `repo_results` gains `naca0012_surrogate`, which imports those five
  checks as reference checks with the study's own bounds, and states what the case does not claim — the suction peak
  is 41 % low even though the whole curve is within 14 %, because a field-trained surrogate smooths the one point
  where the potential flow is singular. `_record_checks` is now one helper shared by the cold-plate, stack and NACA
  imports, and it reads a verdict recorded as 0/1 as well as a boolean while skipping records that carry none.
