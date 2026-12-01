## What this is

The piece that unblocks six families (queue items 10–15), and the one thing that stands between the 3-D half of the
campaign and any machine time at all.

## The diagnosis was wrong, and this is the correction

The queue said the 3-D families were blocked by a missing **extractor**. They are not. `lpm_families_3d.py` already
carries the analytic families and the corpus (`shift_wing.npz`) already stores full 3-D surfaces (81, 2048, 3). There
is nothing to extract.

What is missing is a **case writer**: geometry → mesh → boundary conditions → solver, for a 3-D case. Converting a
family means *solving* it, and solving needs a case to run.

## What already exists

`pinneapple_design.aero.case.write_case` writes a 2-D case. It is the model for what this issue asks: a function that
takes the family's `geometry_params` and `operating_params` and returns the files of a runnable case. The 3-D version
does not exist, and every one of the six families needs it.

## Scope for the first one

Item 10, the 3-D wing, because the other five repeat what it teaches. Concretely:

1. **Geometry** from `geometry_params` — chord, span, sweep, twist, airfoil section — as a closed surface.
2. **Mesh.** Does not need to be good, needs to be defensible: a structured or semi-structured mesh with a boundary
   layer, plus a mesh-refinement study, because a 3-D case with no refinement study is not evidence of anything.
3. **Boundary conditions**: inlet, outlet, far field, wall, and the symmetry plane if the case is half-span.
4. **Solver.** OpenFOAM native on macOS (the `gerlero` cask already installed) is roughly 150× faster than the
   amd64 container, so this is the path unless something rules it out.
5. **Verification.** The analytic family gives the field, so the case can be checked against it directly in the limit
   where the two must agree — and lift and drag against a published finite-wing reference.

## Done when

`python -m benchmarks.lpm_cadeia --lista` shows item 10 as launchable with its command; the case runs; and the family
card carries the split, the OOD reference and the held-out error measured against its own verification formula — the
same structure as the 2-D cards.

## Context

- Umbrella for the six conversions and the missile family: #2727.
- The queue with the reason for each item: `benchmarks/lpm_cadeia.py` and `docs/campaign/retomada.md`.
- The 2-D writer this should imitate: `pinneapple_design/aero/case.py`.
