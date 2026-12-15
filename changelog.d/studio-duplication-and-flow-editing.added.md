Two halves of "the Studio consumes library APIs and duplicates no computation", both measured rather than asserted.

**`pinneapple_studio.duplication`** audits every app in `apps/` three ways: does it import anything from this
repository, does it define functions that touch `numpy`/`scipy`/`torch`, and does any of its function bodies match a
library function structurally (names normalised, docstrings dropped, trivial bodies excluded below 25 AST nodes).
The result on this tree: **69 apps, 66 delegate, 3 have no Python of their own, 0 copy a library function, 0 compute
without the library**, with 31 apps doing numerics of their own and every one of them backed by an import.
`python -m pinneapple_studio duplication` writes `docs/studio/DUPLICATION.md` and exits 1 on a finding.

The detection was checked against a synthetic tree before the clean result was believed: an app that solves a
Laplacian with `numpy` and imports nothing is reported as `computes alone`, an app whose body is a renamed copy of a
library function is reported as `duplicates` with both locations, and an app with no Python is *declared*, not
judged. The first version of the numeric detector only saw `numpy.zeros(...)` written in full and missed every app
that writes `np.` — which is every app — so the floor it reported was 13 instead of 31 apps doing numerics.

**`pinneapple_flow.schema.Flow`** gains the verbs an editor needs: `add_node`, `connect`, `disconnect`,
`remove_node`, `set_params` and `check`. Each one either leaves the document valid or raises with the reason —
removing a node takes its edges with it, a duplicate id or a self-connection is refused, and `check()` raises with
the issues instead of a message. A pipeline is therefore built in code, saved as the same JSON a canvas writes, and
run headlessly by the engine: the test builds two nodes, saves, runs, and the mesh that comes back has the `n` the
parameters asked for — then edits that parameter and shows the artifact change.
