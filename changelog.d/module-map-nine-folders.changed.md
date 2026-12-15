The README's module map listed 32 of the 52 packages the repository ships -- every module added after the map was
written was missing from it, including `pinneapple_check`, `pinneapple_stability`, `pinneapple_pipeline`,
`pinneapple_estimators`, `pinneapple_intent`, `pinneapple_advisor`, `pinneapple_mcp` and `pinneapple_studio`. It also
had a group holding a single module, and a `└──` whose continuation line ran into the next entry.

It is now nine folders, each with several modules, and the tree says what belongs with what before it says how many
packages there are: Problems and physics (7), Models and training (5), Simulation and design (4), Trust, verification
and decisions (6), Data and knowledge (5), Visualisation and apps (5), Ways in: words, agents and speculative studies
(5), Running and operating (7), Platform and distribution (4). The three compatibility aliases (`pinneapple_models`,
`pinneapple_solvers`, `pinneapple_train`) are stated below the block rather than drawn as if they were peers.

The folders are the map, not the disk: the packages still live side by side at the repository root, and
`docs/architecture/package_surface_proposal.md` records why merging them physically is the second step -- 400-odd
import sites depend on the current names, and the front door (`pp.__all__`, 45 names) already carries the
organisation a reader meets first.
