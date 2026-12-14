Two things an inverse study has to guarantee, and neither was.

**The answer has to be the reference's.** `verify_candidates` could re-run a front against an independent evaluator, but
nothing in the package said "this design is the answer because the reference measured it". `select_verified` does:
the front proposes candidates, the reference measures them, and a design is in the answer only if the **reference**
found it feasible. Each entry carries the reference's outputs beside the surrogate's and their relative error, so the
gap is visible on the answer itself. `require_verified` refuses when nothing survived — a run where the reference
failed selects nothing rather than falling back to what the surrogate liked.

**A manufacturing limit has to be a constraint.** `ManufacturabilityConstraint` only added a smoothness penalty to the
objective, and its `satisfied()` returned `True` unconditionally. A penalty can be bought back by a better number
somewhere else, which is exactly how a design nobody can build reaches the front.
`pinneapple_design.design_optimizer.manufacturing` expresses the rules on the **design vector** — a minimum wall, a
stock step, a ratio band, a smoothness limit — each producing a normalised violation in the same form as an output
limit. `DesignProblem.manufacturing` folds those columns into `Evaluations.G`, so they enter `feasible` and a design
that breaks one is not on the front whatever its objectives. Every rule refuses to be built if it cannot be evaluated
(a missing value, an unknown kind, an empty ratio band), and a rule naming a variable the design space does not vary is
refused before anything is solved.
