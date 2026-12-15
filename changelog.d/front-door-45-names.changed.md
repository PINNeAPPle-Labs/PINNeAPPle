`pp.__all__` was an inventory: 298 names, everything importable presented as equally important, which is
the same as presenting nothing as important. It is now 45 -- the first screen of the README (`doctor`,
`recommend`, `new`, `card`, `trust_card`, `quickstart`), a problem and its verbs, the model helpers, the ten
namespaces the platform is made of plus the ones the guides open with, the symbolic PDE with its boundaries,
and `advanced`.

Nothing was removed from `pp`. The other names still answer, and the 99 lazy submodules are the same objects
under the new `pp.advanced` (`pp.advanced.cfd is pp.cfd`), which forwards the package's own tables rather
than keeping a second copy of them. What changed is what the package claims about itself:
`from pinneapple import *` and an editor's completion popup now show the doorway.

`tests/test_front_door.py` freezes the list, so a name enters the doorway by editing a decision instead of
by someone re-exporting a symbol in passing. `pyproject.toml` stops asking `pinneapple/__init__.py` to
justify its re-exports, since re-exporting is what a facade does.
`docs/architecture/public_namespace.md` and `package_surface_proposal.md` record the change; Phase 2 of that
proposal (52 distributions becoming 12) is untouched.
