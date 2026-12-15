# Package surface — what a newcomer actually sees, and what to do about it

Feedback that started this note, in one sentence: *"when the user opens the repository they are scared by how many
modules there are; maybe fewer folders, with the modules organised inside them, would be better."*

The instinct is right and the fix is not where it looks. A newcomer does not count directories — they type
`import pinneapple` and read what comes back. So the surface is measured on both axes, below, and the proposal is
ordered by what a person meets first.

## Measured on 2026-12-15

| What | Count |
|---|---|
| Top-level `pinneapple*` distributions | **52** |
| Python files in them | 3 499 |
| Lines of library code | 883 384 |
| Folders at the repository root | 77 |
| Names in `dir(pinneapple)` | **212** |
| Lazy submodules reachable from `pp` | 99 |
| Lazy attributes reachable from `pp` | 75 |
| Names advertised in `pp.__all__` | **298** → **45** (Phase 1, same day) |

Two facts make the problem tractable:

- **Eleven packages hold 80 % of the code** (simulation 137k, analysis 98k, physics 85k, neural 73k, design 67k,
  systems 63k, data 52k, tools 49k, arena 34k, flow 25k, core 18k). The other 41 are small.
- **29 packages are under 5 000 lines and together hold 7.3 % of the code** (64 422 lines). They are the ones that
  inflate the directory count, and moving them is a bounded job: the table at the end counts, for each, how many
  files import it today.

The 298 advertised names are the real first contact. Nobody is frightened by `pinneapple_hub/`; they are frightened by
a namespace where `pp.new`, `pp.card`, `pp.zzz…` and 290 others all look equally important, with no signal about which
ten matter.

## Recommendation: shrink the doorway first, merge the drawers second

Doing it in the other order is the expensive mistake: merging 29 packages renames import paths that 200+ files depend
on, and the newcomer still meets 298 names afterwards. The surface is what they see; the directories are what we
maintain.

### Phase 1 — `pp` advertises eight namespaces (days, reversible, no renames) — **done 2026-12-15**

The ten verbs of the platform are problem, geometry, mesh, dataset, solve, surrogate, veriphysics, uncertainty, twin,
deploy. Eight advertised namespaces cover them, plus two doors that are not verbs:

```python
import pinneapple as pp
pp.problem  pp.geometry  pp.mesh  pp.dataset  pp.solve
pp.surrogate  pp.veriphysics  pp.uq  pp.twin  pp.deploy
pp.advanced.*          # everything else, importable and documented, but not advertised
```

`pp.__all__` goes from 298 to about 40 — the ten namespaces plus the handful of top-level objects a tutorial actually
types (`PhysicalProblem`, `solve`, `compare`, `Solution`). Nothing moves on disk; nothing stops working; the 99 lazy
submodules stay reachable, under `advanced` for the ones that are not one of the ten. Two places have to agree with
the change: `tests/test_public_namespace.py` (which guards the map) and the README's first screen.

The signal this buys is the one the feedback is about: the front page cannot lie about what is core.

**Done, 2026-12-15:** `pp.__all__` is 45 names, `pp.advanced` forwards all 99 submodule aliases to the
same objects (`pp.advanced.cfd is pp.cfd`), nothing was removed from `pp`, and `tests/test_front_door.py`
freezes the list so it cannot grow back by accident. The runtime discovery view (`dir(pp)`) is now also constrained to the front door;
`pp.advanced.attributes()` includes the eager legacy exports as well as lazy objects. Physical source grouping under `src/` keeps the import paths intact; the more invasive package mergers below remain a separate proposal.

### Phase 2 — 52 distributions become 12 (weeks, mechanical, with shims)

Merge along the layers the platform already has, not by size:

| Target | Absorbs |
|---|---|
| `pinneapple_core` | `query`, `futures`, `stability` (the contracts and the small primitives) |
| `pinneapple_physics` | `solvers`, `science`, `quantum` (the theory and the family table) |
| `pinneapple_neural` | `models`, `train`, `estimators`, `catalog`, `adaptation` (models, training, the registry) |
| `pinneapple_data` | `pdb`, `atlas`, `integrations` (datasets and their catalogues) |
| `pinneapple_simulation` | `industrial`, `perception` (the physics side of a run) |
| `pinneapple_analysis` | `reason`, `decision`, `advisor` (analysis, decisions, advice) |
| `pinneapple_systems` | `twin3d`, `orchestration` (twins and what runs them) |
| `pinneapple_tools` | `check`, `security`, `registry`, `plugins`, `mcp`, `blender` (the operational edge) |
| `pinneapple_studio` | `app`, `hub`, `flow`, `studio` (the product surface) |
| `pinneapple` | `presets`, `pipeline`, `intent`, `problemdesign` (the façade and the plan) |

Each absorbed distribution keeps its name as a **one-line shim** that re-exports the new home and emits a
`DeprecationWarning` once per process. `import pinneapple_pdb` keeps working for a release, the tests keep passing, and
the repository root loses 40 directories.

Do not merge: the packages whose names appear in artefacts (checkpoint `registry_name`, dataset manifests, the Studio
app ids). A rename there is a data-format change, not a tidy-up.

### Phase 3 — the root, once the merges settle

52 package folders → 12, which is the number of layers the docs already draw. Only then consider a `src/`-style or
`packages/` umbrella; done before Phase 2 it multiplies the import-path churn by the number of packages.

## What it costs, measured

Files that import each of the 29 sub-5 000-line packages today — the work a merge touches:

| Package | Lines | Importing files |
|---|---|---|
| `pinneapple_train` | 150 | 52 |
| `pinneapple_pdb` | 1 925 | 43 |
| `pinneapple_check` | 4 651 | 37 |
| `pinneapple_security` | 3 710 | 36 |
| `pinneapple_registry` | 1 823 | 33 |
| `pinneapple_twin3d` | 4 622 | 31 |
| `pinneapple_catalog` | 3 063 | 22 |
| `pinneapple_stability` | 883 | 21 |
| `pinneapple_models` | 112 | 19 |
| `pinneapple_adaptation` | 2 931 | 17 |
| `pinneapple_solvers` | 287 | 16 |
| `pinneapple_decision` | 2 595 | 16 |
| `pinneapple_blender` | 1 230 | 12 |
| `pinneapple_studio` | 4 285 | 11 |
| `pinneapple_mcp` | 1 689 | 11 |
| `pinneapple_industrial` | 3 208 | 9 |
| `pinneapple_reason` | 3 744 | 9 |
| `pinneapple_science` | 4 239 | 7 |
| `pinneapple_plugins` | 1 616 | 7 |
| `pinneapple_perception` | 1 030 | 7 |
| `pinneapple_estimators` | 1 565 | 7 |
| `pinneapple_app` | 3 691 | 6 |
| `pinneapple_quantum` | 2 621 | 6 |
| `pinneapple_orchestration` | 1 991 | 6 |
| `pinneapple_atlas` | 417 | 5 |
| `pinneapple_futures` | 2 708 | 5 |
| `pinneapple_advisor` | 3 217 | 3 |
| `pinneapple_query` | 254 | 2 |
| `pinneapple_integrations` | 165 | 2 |

With shims, none of those 400-odd import sites has to change on the day of the merge: they change when someone
touches them, and the warning is the reminder.

## The alternative, and why it is not recommended

Renaming the folders and leaving the namespace as it is produces a tidier `ls` and the same first contact: 298 names,
no hierarchy, no signal. It buys the maintainer's comfort, not the newcomer's, and it costs the same imports to fix
later.

## What "ten minutes" should look like

The README's first screen, after Phase 1: install, then a single worked case — a problem, a solver, a verification,
a save — using only the ten advertised namespaces, with one line pointing at `pp.advanced` for everything else. The
test of success is that a newcomer can read that screen and not need the 298.
