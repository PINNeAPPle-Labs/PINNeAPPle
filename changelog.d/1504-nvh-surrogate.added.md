- NVH design sweep and FRF surrogate (#1504): `pinneapple_simulation.numerical_solvers.nvh_bracket` adds a bracket
  family (a clamped plate with a conforming rib on its root half, swept over plate thickness, width and rib height),
  `frf_metrics` (peak frequency refined off the frequency grid, peak amplification and the integral of the response
  across the band), `bracket_case` (modes and FRF by `modal_fem`), and the wiring a study needs -- `simulator`,
  `space`, `physics_checks`, `certify` -- so a sweep becomes a `pinneapple_autolab.study` dataset with the response
  curve as a field and the three numbers as targets. `examples/nvh_bracket/` runs it: 48 space-filling designs, 13 held
  out on plate thickness, GP / MLP ensemble / quadratic versus POD-GP / POD-MLP / POD-RBF at equal data, and a
  certification per surrogate. Measured held-out errors on the test designs: peak frequency 1.4 % (R^2 0.999), peak
  amplification 6.5 % (R^2 0.987), band integral 6.4 % (R^2 0.990), the dB curve 1.9 % relative L2 (2.0 dB rms);
  extrapolation to the thicker plates is no worse (0.46 %, 2.7 %, 2.1 %, 2.8 %). The metric itself is held to the
  closed-form single-degree-of-freedom peak (1e-3), the family's plain-plate member to Blevins (0.5 % on a narrow
  section) and the modal sum to the direct complex solve (3e-6 at the peak). Guide: `docs/guides/nvh.md`.
