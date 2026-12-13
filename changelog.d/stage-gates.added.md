- **`pinneapple_veriphysics.stage_gates`: which pipeline stage has a verification gate, and which does
  not.** The gates existed as separate modules (`surrogate_gates`, `uncertainty_gate`, `mesh_views`,
  `tabular_gates`) and a reader found them by guessing at file names; three of the eleven stages the
  program names had no gate at all and nothing said so. The table names the callable per stage —
  resolved by a test, so it cannot drift — or states why there is none and which phase closes it.
  Seven of eleven have a gate today; geometry, inverse, multiphysics and twin do not.

- The same module records how the program's five verdict words map onto the four the library uses. There
  is deliberately no separate ERROR state: a check that raised is `passed=None`, exactly like one that
  did not run, because a crashed check is not evidence either way.
