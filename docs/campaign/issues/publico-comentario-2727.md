## Correction, and where the first step lives

This umbrella says the six families are blocked by a missing **extractor**. That was wrong, and the correction matters
because it changes what the first day of work is.

`lpm_families_3d.py` already carries the analytic families and the corpus (`shift_wing.npz`) already stores full 3-D
surfaces (81, 2048, 3) — there is nothing left to extract. Converting a family means **solving** it, and solving needs
a case: geometry → mesh → boundary conditions → solver. What does not exist is a **3-D case writer**. The 2-D one does
(`pinneapple_design/aero/case.py`); the 3-D one does not.

So the six conversions are not six first steps. They are one first step and five repetitions:

- **#2728** — write the 3-D case writer, scoped to item 10 (the wing), with the mesh-refinement study and the
  verification formula it has to match.

When that lands, item 10 gains its command in `benchmarks/lpm_cadeia.py` and items 11–16 unblock in sequence, which is
exactly the "done when" of this issue.

`python -m benchmarks.lpm_cadeia --lista` already says this, per entry, with the reason. The queue was corrected on
30/11/2026 so that it stops promising an extractor that was never the problem.
