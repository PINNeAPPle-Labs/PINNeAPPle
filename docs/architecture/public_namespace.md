# Public namespace

This is the decision behind roadmap item X17 (#201): what `import pinneapple as pp`
exposes, and how the project describes itself. It is a target, not a description
of the current release — the "today" column says what exists, because a target
map that pretends to be current is worse than none.

## Positioning

PINNeAPPle is a physics computing framework. A physics-informed neural network
is one technology inside it, not the thing it is: the same problem can be solved
by a solver, a surrogate, an operator, a reduced-order model or a hybrid, and the
library's job is to let a reader compare them and know when to trust each one.

That gives one sentence for the README and one for the docs:

- **One line:** a physics computing framework where a PINN is one method among
  several, and every result carries the evidence that it still holds.
- **What it refuses to be:** a PINN training library with solvers attached. When
  a classical solver is cheaper and sufficient, saying so is a correct answer.

The consequence for the API: the front doors are `pp.solve`, `pp.compare`,
`pp.validate` and `pp.design`, which are method-agnostic. `pp.build_model` and
`pp.Trainer` are still public, but they are the door for someone who already
decided to train a neural network.

## The front door, as built (2026-12-15)

`pp.__all__` is 46 names: the first screen of the README (`doctor`, `recommend`, `new`, `card`,
`trust_card`, `quickstart`), a problem and its verbs (`get_preset` … `MethodNotAvailable`),
`build_model`/`list_models`/`load_checkpoint`, the ten namespaces the platform is made of plus the
ones the guides open with (`problem`, `geometry`, `mesh`, `dataset`, `surrogate`, `lpm`, `veriphysics`,
`uq`, `twin`, `deploy`, `zoo`, `presets`, `data`, `models`, `solvers`, `design`, `viz`, `decision`,
`validate`), the symbolic PDE and its boundaries, and `advanced`.

It was 298. Nothing was removed from `pp`: the legacy names still answer, and the lazy
submodules are the same objects under `pp.advanced` (`pp.advanced.cfd is pp.cfd`). What changed is
what the package *claims*: `from pinneapple import *` and ``dir(pp)`` now show the
doorway instead of an inventory, including after lazy modules have been opened. Editors that use
Python runtime discovery inherit that view; static analysers may still display the full source API.
Use ``dir(pp.advanced)``, ``pp.advanced.namespaces()`` and ``pp.advanced.attributes()`` to discover the
full set of registered namespaces and eager/lazy object aliases. Direct legacy imports such as
``from pinneapple import Trainer`` remain valid. `tests/test_front_door.py` freezes the list, so adding a name to it
is an edit to a decision rather than something that happens by re-exporting a symbol in passing.

Phase 2 of `package_surface_proposal.md` — 52 distributions becoming 12 — is untouched by this: the
drawers are where they were.

## Target map

| Namespace | Holds | Today |
|---|---|---|
| `pp.physics` | `PhysicalProblem`, `Parameter`, `Quantity`, presets, PDE families, dimensional checking | Resolves to `pinneapple_physics.composable`, which is narrower than the target: `pp.PhysicalProblem`, `pp.check_dimensions` (#205) and `pp.tensor` are top level, and the other pieces are `pp.env`, `pp.pinn`, `pp.symbolic`, `pp.presets` |
| `pp.data` | `PhysicalSample`, collation, collocation, dataset audit, lineage | Lazy: `pp.data` → `pinneapple_data` |
| `pp.nn` | Architectures, training policy, losses, weight balancers | Missing. `pp.models` (`pinneapple_models`) and `pp.train` (`pinneapple_train`) exist |
| `pp.optim` | Optimizers, schedulers, design optimization, Bayesian optimization | Missing. Spread over `pp.design_opt` and `pinneapple_neural` |
| `pp.linalg` | Linear algebra the physics code needs and NumPy does not name | Exists: `pp.linalg` → `pinneapple_analysis.linalg` — `LinearOperator`, `arnoldi`, `pod`, `modal_analysis`, `condition_estimate`, `adjoint_sensitivity` (#202) |
| `pp.sparse` | Sparse operators, assembly, matrix-free products | Does not exist |
| `pp.domain` | The region a problem is posed on: contains, sample interior/boundary, volume | Exists: `pp.domain.Domain` is `pinneapple_core.domain.Domain` — the same class, so `isinstance` holds across the two. The *other* meaning of "domain" (the axes of a system with their units) is `pp.problem.Domain`, a different object on purpose |
| `pp.geometry` | SDF/CSG primitives, parametric geometries, CAD import | Partial: `pp.geometry.Geometry` is `pinneapple_core.geometry.Geometry` (a domain with named boundary parts) and the CSG primitives are `pinneapple_design.geometry`'s. The file formats (STEP, DXF, STL, IGES) are not bound here yet — phase 03 of `docs/program/status.json` records which of them round-trip |
| `pp.mesh` | Mesh containers, quality, repair, meshing adapters | Exists: `pp.mesh.Mesh` is `pinneapple_core.mesh.Mesh` (simplex 1-D/2-D/3-D with exact P1 operators) and `pp.mesh.generate_mesh` is the gmsh mesher in `pinneapple_design`, with its per-element quality record. `pp.cae` (`pinneapple_data.cae`) is the dataset side of a mesh, not the mesher |
| `pp.problem` | The declarative specification: domain, fields, materials, parameters, equations, conditions | Exists: the thirteen models of `pinneapple_core.ontology` (#204), with `extra="forbid"` and a unit on every quantity. A *before-execution* consistency check is still missing (phase 05) |
| `pp.solver` | Classical solvers (FEM/FVM/FDM/LBM/SPH) and external adapters | Missing under that name: `pp.solvers` → `pinneapple_solvers` |
| `pp.surrogate` | Operator networks, GNNs, ROMs, hybrid surrogates | Resolves to `pinneapple/surrogate.py`: `pipeline`, `fit`, `benchmark`, `load`, `uncertainty`, `calibrate` over `pinneapple_pipeline`. The operator/GNN/ROM families themselves stay in `pinneapple_neural` and `pp.benchmark` |
| `pp.lpm` | Design-space models and LPM training | Public: `families`, `architectures`, `generate_dataset`, `fit`, `benchmark`, `load`, `predict`, `card` over the native LPM pipeline (including the geometry-token and optional PhysicsNeMo backbones) |
| `pp.viz` | Field rendering, viewers, exports for figures and 3D | Exists, but points at `pinneapple_tools.visualization.studio` (the Studio scene builder), not the figure style |
| `pp.analysis` | Validation, verification, uncertainty, sensitivity, cost | Resolves to `pinneapple_core.analysis` — the analysis contract (`analysis`, `analyses`, `run_analysis`, `analysis_card`). Validation, uncertainty and sensitivity stay in `pp.uncertainty`, `pp.sensitivity`, `pp.inverse` |
| `pp.decision` | What to run next, never the physical result | Exists: `pp.decision` and `pp.decide` |
| `pp.experiments` | `Experiment`, reproducible runs, artifacts, evidence | Partial: `pp.experiments.reproduce(id)` answers `reproduced` / `divergent` / `refused` for a recorded run (#1480); `Experiment` itself stays top level and `pp.artifact` holds the `.ppx` container |
| `pp.workflows` | DAG execution, executors, run events | Missing. `pinneapple_core.workflows`, reachable as `pp.core` |

## Rules the map enforces

1. **A namespace names a plane, not a package.** `pp.data` is the data plane;
   it is not a promise that every symbol lives in `pinneapple_data`. The seven
   planes are described in [the plane model](seven_planes.md).
2. **Two names for one thing, never three.** When a namespace is added, the
   older top-level symbol stays as a documented alias for at least one minor
   release, and `docs/api_stability.md` records the removal.
3. **Nothing is added to `pp` that is not stable.** A new capability lands in
   its package first; promotion to `pp.<namespace>` happens when a test pins the
   contract.
4. **A method-specific door is named as such.** `pp.build_model`, `pp.Trainer`
   and `pp.list_models` say "neural network" in their docstrings, so nobody
   arrives at the library believing it can only train one.
5. **The map is checked, not trusted.** `tests/test_public_namespace.py` asserts
   which names resolve and which raise, so a rename cannot pass silently.

## Migration

The aliases are additive: each is a thin module that binds names the library already defines, with
a test asserting *identity* rather than availability — ``pp.mesh.Mesh is pinneapple_core.mesh.Mesh``
— because a second class with the same name would break every ``isinstance`` the solvers rely on.
None of them changes the underlying package layout.

Done: `pp.domain`, `pp.geometry`, `pp.mesh` and `pp.problem`, the four a user needs before they can
see a physics problem at all (`docs/program/ROADMAP.md`, phases 02-05). `pp.physics`, `pp.surrogate`
and `pp.analysis` resolve today, but onto narrower packages than this map describes, and the rows
above say which.

Still missing, in the order they unblock the most: `pp.nn` and `pp.optim` (the training surface),
`pp.solver` (the name the external adapters are looked for under), `pp.sparse` and `pp.workflows`.

`tests/test_public_namespace.py` pins both halves: a namespace in `NOT_YET` that starts resolving
fails the test, so the map and the code can only move together. It had gone stale — `physics`,
`surrogate` and `analysis` were resolving for months while this page called them missing — which is
how the three rows above came to be corrected in the same change that fixed the test.

