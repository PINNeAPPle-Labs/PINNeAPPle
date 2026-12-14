`pp`'s solver selector ranked families on `pde.kind` and `dim` alone, which is a claim about the equation and
not about the case. `pinneapple_physics.solver_selection` now checks two more things before it ranks.

**The case.** `REQUIREMENTS` records what each family's own citation in `_CLASSICAL_SOLVER_SCOPE` says it needs —
a box with bounds, every wall at zero, an end value that does not change in time — and a family that fails one is
dropped *before* the ranking rather than caveated after it. `fdm3d` documents "Dirichlet zero on all 6 faces" and
refuses any other wall by name, so `transient_heat_3d` with `T_boundary` at 300 K no longer selects it; the
selection falls through to the next family and the note says which condition asked for what. A requirement that
cannot be decided — a condition with no `value_fn` — keeps the family rather than dropping it on a guess, and
nothing is listed in `REQUIREMENTS` that its citation does not say.

**The record.** `evidence_table()` reads `pinneapple_catalog/method_status.json`, the one authority in this
repository allowed to call a method validated, and maps each family to the methods whose `code` cites its module.
A family recorded as `untested` is demoted below every family with any record; a family no method cites is reported
as `unrecorded`, not as verified. `Selection` carries `evidence` (family, status) for every candidate and
`excluded` (family, reason) for everything ruled out, and the notes name the record behind the choice — so a caller
is never told a family was validated when nothing here claims it was exercised. Twelve of the seventeen families
are `unrecorded`; that is now visible instead of implied.

Periodicity is still undecidable from a `ProblemSpec`, so the spectral families remain ranked on documented scope
alone. The orchestrator's own caveat says so and it is recorded as remaining work.
