- `crash_fem`:
  - An eroded element no longer builds stress, plastic strain or plastic work after it is removed. Previously its
    energies and stored fields kept integrating, so eroding designs reported phantom internal energy and were flagged
    `out_of_envelope`.
  - The contact penalty is resized to the mass a node keeps after erosion. Without it, the contact diverged on thin
    offset designs.
  - The contact normal of a moving pole comes from its current centre.
  - The energy gate counts the body's initial kinetic energy and takes the obstacle's work as its force times its own
    velocity. It is valid for contact without friction and without eroded elements: friction dissipation and the energy
    removed by erosion are not accounted for yet.
  - Effect: on 24 Latin-hypercube pole-impact designs, 9 were dropped as out of envelope before these fixes and 0
    after. These designs erode, so the missing flag is not a certificate of energy conservation.
- `crash_cases.sample_design`: now a real Latin hypercube. It used the same stratum for every variable, so all seven
  design variables were perfectly correlated.
- `crash_cases.END_TIME_MAX`: same value, now described as the limit of what was verified; validity beyond it has not
  been established.
- `pipelines.pole_impact` now works where `fork` does not exist (Windows).
- New: `examples/crash_verification/verify.py` checks the solver against an exact elastic wave solution, an
  independent 1-D elastic-plastic bar, Galilean invariance and momentum conservation.
