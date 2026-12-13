- **A problem specification is now checked before it runs.** `pp.problem.check(spec)` returns every
  reason a case is not solvable as written and `pp.problem.require_consistent(spec)` raises
  `InconsistentProblem` with all of them at once: a PDE over a field or coordinate that is not
  declared, an interface condition that does not name exactly two fields, a tag selector with no tag,
  a high-order Neumann condition with no coordinate, duplicate condition names, a bound on an axis
  that does not exist, negative sample counts. The check refuses the contradictions and only *flags*
  the suspicious — a coupled system legitimately closes a variable without a condition per unknown,
  and a condition may name a flux (`q_heat`) or a coefficient (`h`, `T_ref`) rather than a model
  output. Every one of the 76 shipped presets passes with zero errors, which is what the test
  asserts: three rules were wrong when first written, and the catalogue is what said so.
