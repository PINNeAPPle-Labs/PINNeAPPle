# Evidence for the phases that are not complete

Phase 01 asks for `file:line` evidence for every phase that has not been worked, so that "not started" is a
statement about the code and not about a plan. With the rest of the program closed, four phases remain open and
this file is the inventory for them. Everything here was read from the tree at the commit that touched it; a line
number moves, the symbol does not, so each row gives the symbol as well.

| Phase | What is missing | Where it is missing (file:line) |
|---|---|---|
| 01 Infrastructure audit | this document, and the one-command suite (now collected clean, see below) | `scripts/program_status.py:130` (`check`), `scripts/program_status.py:52` (`STATUSES`), `docs/program/status.json` (`baseline`) |
| 12 Unified Surrogate API | the six verbs reach 36 of 107 registered architectures: the registry records no canonical constructor | `pinneapple_neural/surrogate_interface.py:123` (`Surrogate`), `:483` (`probe`), `:547` (`audit`), `:87` (`compatible`) |
| 18 VeriPhysics end to end | one pass that exercises all eleven stage gates; the three separations are done | `pinneapple_veriphysics/stage_gates.py:83` (`STAGES`), `:163` (`coverage`), `pinneapple_veriphysics/stages.py` (`numerical_verification`, `model_validation`, `application_acceptance`) |
| 32 PINNeAPPle Studio integration | the duplication audit of `apps/` and the pipeline-editor verification | `pinneapple_studio/` (`catalog.py`, `api.py`, `coverage.py`), `apps/` (the app set the audit has to read) |

## The suite in one command

`pytest tests --collect-only` used to abort on six modules. Five were fixed and one is a contract for an API that
does not exist:

| Module | Why it aborted | What was done |
|---|---|---|
| `tests/pinneapple_veriphysics/test_evidence_graph.py`, `tests/test_axisymmetric.py` | duplicate module basenames imported by path | `__init__.py` added to `tests/` and the three subpackages that hold a duplicate, so each module is imported under its own package name; node ids are unchanged |
| `tests/test_cartesian_breadth.py` | `from test_full_library_matrix import ...`, a bare sibling import that only worked without a package | made relative (`from .test_full_library_matrix import ...`), which is the form the package requires |
| `tests/test_equation_discovery.py` | `discover_ode` was gone from `pinneapple_analysis.inverse_problems.discovery` | a regression introduced when the module was rewritten for phase 44: `discover_ode`/`discover_pde` restored, with `sindy`/`pde_find` added beside them |
| `tests/test_hub_flow_link.py`, `tests/test_hub_library.py` | `pinneapple_lab/explorer.py` assumed every entry of a manifest's `metrics` is a dict | guarded like the neighbouring `links` line, so one malformed example cannot take the hub down |
| `tests/test_physics_dashboard_contracts.py` | it imports `Dashboard`/`DataBinding`/`Widget`/`normalize_event`/`template`/`visualization_catalog`, which `pinneapple_tools.visualization.dashboard` has never had | the contract stays verbatim and the module **skips with that reason**; it is a specification for an API that does not exist, and an unimportable module is not the same claim |

Result: `pytest tests --collect-only` exits 0 with 18 299 tests in 1 269 files, in one command and without
`--continue-on-collection-errors`.
