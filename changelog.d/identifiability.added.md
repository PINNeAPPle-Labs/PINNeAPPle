- **`pp.problem.analyse`: which fields a specification actually determines, decided structurally.** The
  consistency pass warns when a solved field has no condition of its own, and 17 of the 76 shipped presets
  trip it — all false alarms, because in a coupled system a variable is closed *through the system* (pressure
  in an incompressible solve has no boundary condition and is still determined). The rule is now a
  reachability question: a field is determined if a condition names it, or if it is coupled — by the PDE term
  or by an `interface` — to a field that is. A component with no condition anywhere is genuinely
  under-determined and `require_identifiable` refuses it. **76/76 shipped presets are well posed.**

- Three things the rule had to learn from the library: a thermal Neumann condition names the *flux*
  (`q_heat`, `h`, `T_ref`) and carries the solved field in `thermal_bc`, so reading only `fields` made four
  thermal presets look unconstrained; a specification with no conditions at all is an integral equation or a
  surrogate, not a bug; and a declared field the equation does not solve is an **output** — `von_mises_2d`
  computes `vm` from the displacement.

- `pp.solve` now runs the consistency and identifiability passes as a precondition (`preflight=True`). The
  limit is stated in the module: this is not a rank test, and it can say a component has *no* condition, not
  that it has *enough*.
