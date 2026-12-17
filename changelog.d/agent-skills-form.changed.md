The 500 skills landed in #3642 as one template repeated 500 times: 20 of the 31 lines in a specialist skill were
boilerplate, and one identical block of fourteen evidence lines covered 250 of them. `## Ground every claim` is now
`## Evidence rules` — four lines, the same in every file and enforced as identical by `tests/test_agent_skills.py`,
with the full policy left where it already lived, in `AGENTS.md`. Nothing was dropped from the workflows or the
deliverables.

Each skill now opens with a `**Route** — ...` line: the skills to hand off to for the question this one does not
answer. With 500 entries in a flat directory, that line is the navigation the catalog could not give an agent that
has loaded exactly one skill. The routing line follows the category, and the test fails if one names no other skill
or if the evidence block drifts.

Reference annotations stopped being filler. "related implementation or package entry point" and its two siblings
(written 750 times) became what the file actually is: a package entry point, an implementation to read before
citing, or a guide to check against the code.

And the pack gained the layer it was missing: six general skills that are not tied to a model family —
`pinneapple-setup` (is the environment ready, and what can it not run), `pinneapple-navigate` (where a capability
lives and whether it is public), `pinneapple-debug` (failures, including the macOS two-OpenMP segfault),
`pinneapple-report` (a number without an artefact is not a result), `pinneapple-reproduce` (re-earn a published
number and state the gap) and `pinneapple-review` (leakage, units, envelope, baseline, evidence of execution).
They are procedures of four to five steps rather than pointers, and the test holds them to that.

The catalog is 506 skills in 14 categories. `catalog.json` no longer carries a `source_ref` that pointed at an
intermediate commit of the branch it was generated from — nothing read it and it was already wrong.
