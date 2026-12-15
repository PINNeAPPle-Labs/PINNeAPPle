- **aiphysics.org: the NAFEMS plate, with the peak from a formula and the field from a fitted basis** —
  `pinneapple_arena.aiphysics.plate` reads a plate pack (`training.csv`, per-case VTUs, `case_meta.yml`), calibrates the
  Howland/Peterson net-section concentration on the pack and fits a short basis in `a/r` and the second angular
  harmonic, whose coefficients are regressed on `d/W` across cases. Measured on the real D1 pack, leave-one-out over
  all 19 cases: **S1 R² 0.909 mean (0.780 worst)** and **peak error 0.62 % mean (2.01 % worst)**, against 0.76 mean for
  Kirsch's infinite-plate field (negative on one case, because a plate at `d/W = 0.8` is not an infinite plate) and
  4.04 % worst for the uncalibrated formula. The module reports both errors separately instead of pretending one
  construction produced both numbers, and **refuses a case whose hole is offset** rather than silently centring it —
  D5 and D6 move the hole, which is exactly where the formula stops applying. `pack_directory` now also leaves
  `__pycache__`, `*.pyc` and editor files out of an archive, and `check_archive` warns when one is shipped.
