`docs/architecture/package_surface_proposal.md` answers the feedback that the repository is intimidating to open. It
measures both axes before proposing anything: 52 distributions and 77 root folders on one side, and on the other the
numbers a newcomer actually meets — 212 names in `dir(pinneapple)`, 99 lazy submodules and **298 names in
`pp.__all__`**.

The proposal is ordered by that distinction: the fear comes from the doorway, not from the drawers. Phase 1 shrinks
what `pp` advertises to the ten namespaces that are the platform's verbs (problem, geometry, mesh, dataset, solve,
surrogate, veriphysics, uncertainty, twin, deploy), with everything else reachable under `pp.advanced` — no file moves,
nothing stops working. Phase 2 merges the 29 distributions under 5 000 lines (7.3 % of the code) into the twelve
layers the docs already draw, each old name surviving as a one-line shim. The note carries the measured cost of every
merge: the files that import each small package today.
