# Duplication register

Every entry here was met while working the program, and each was checked in the checkout rather than
remembered. An entry is not necessarily a defect: some duplicates are deliberate and documented (the
two meanings of "domain"), and the register says which. What it exists to prevent is the third
implementation nobody decided on.

The verdict vocabulary is the one the program uses:

- **merged** — one implementation, and the other path now delegates to it.
- **bridged** — both remain, reachable from one namespace, with a test asserting they are the same
  objects so they cannot drift.
- **deliberate** — the two are different concepts that share a name; documented where a user meets
  them.
- **open** — a real duplication with no decision yet; named so the decision is not lost.

| # | Duplication | Evidence | Verdict |
|---|---|---|---|
| 1 | Two linear-algebra layers: operators/POD/modal in `pinneapple_analysis/linalg.py`, the solvers in `pinneapple_analysis/numerics/linalg.py` | `pp.linalg` exposed only the first, so "how do I solve Ax = b" had no answer under that name (phase 08) | **bridged** — the six solver families are re-exported into `pp.linalg`; `tests/test_linalg_solvers.py::test_the_solvers_are_the_same_objects_as_the_numerics_ones` asserts identity |
| 2 | Two `Domain` concepts: the meshed region in `pinneapple_core/domain.py`, the axes-with-units record in `pinneapple_core/ontology.py` | `pp.domain.Domain` vs `pp.problem.Domain` | **deliberate** — a region you can sample and a declarative axis list are different objects; conflating them is what the ontology (#204) exists to stop. Both docstrings and `tests/test_unified_namespaces.py::test_the_two_meanings_of_domain_are_different_objects` say so |
| 3 | Three geometry entry points: `pp.geom` → `pinneapple_design.geometry`, `pp.geometries`, and `pinneapple_core.geometry` | `docs/architecture/public_namespace.md` records `pp.geom`/`pp.geometries`; `pp.geometry` was missing entirely | **bridged** — `pp.geometry` binds the core shape and the design layer's CSG primitives; the file-format readers are still unbound on purpose (phase 03) |
| 4 | Two material sources: `pinneapple_core/ontology.Material` (validated, units required) and the `MATERIALS` dict in `pinneapple_physics/closed_form/plate_fin_heatsink.py` | the closed-form module carries its own `dict[str, dict[str, float]]` with no unit and no source | **open** — the ontology refuses a property without a unit, so the closed-form table is the one place a physical property is a bare number. Closing it belongs to phase 34 |
| 5 | Two report paths: `pinneapple_veriphysics.dossier` (evidence, HTML) and `pinneapple_autolab.study.report` (study, PDF) | named as an open decision in `docs/program/ROADMAP.md` | **open** — which one owns `pp.report` is a product decision, not a refactor |
| 6 | Two artifact/asset layers: `pinneapple_core/artifact.py` (`.ppx`, sha256 per member) and `pinneapple_data/schema` (data bundles with their own gates) | phase 41: the registry covers a solved result and a model, not a mesh, dataset or twin | **open** — one content-addressed container for every asset type is the target; today they are separate containers with separate verification |
| 7 | Two surrogate front doors: `pp.surrogate` (`pinneapple/surrogate.py`: pipeline/fit/benchmark) and `pp.surrogates` (`pinneapple_arena.factory`) | both resolve, with different shapes | **open** — the singular is the pipeline, the plural is the factory; a user cannot tell from the names. Decide before phase 12 closes |
| 8 | Test-module basenames repeated across `tests/` and `tests/<subdir>/` | `tests/test_axisymmetric.py` vs `tests/pinneapple_physics/test_axisymmetric.py`, and `tests/pinneapple_veriphysics/test_evidence_graph.py` — both abort a full-suite collection | **open** — the suite cannot be collected in one command until the names are disambiguated or `__init__.py` files added |

## How this register is kept

It is written by hand, because a machine cannot tell a deliberate pair from an accidental one, and
guessing that would be worse than the duplication. The rule that keeps it honest is the one used
here: every row names the file it was observed in, and a row is removed only by the change that
merges or settles it — not by an audit that no longer finds it.
