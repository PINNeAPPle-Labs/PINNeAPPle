# The 44-phase program

The single plan for turning PINNeAPPle into a coherent, general-purpose computational engineering
and Physics AI platform, with VeriPhysics as its independent verification, validation, uncertainty
and credibility layer.

The rows live in [status.json](status.json) and nowhere else — one machine-checked file with the 44
phases, their dependencies and their acceptance criteria. This page is the reasoning behind that
file: what the audit found, why the order is what it is, and what "done" is allowed to mean.

```bash
python scripts/program_status.py --check       # the file cannot contradict itself
python scripts/program_status.py --table       # the 44 rows and their progress
python scripts/program_status.py --unblocked   # what can be started now
```

## What this program is, and what it refuses to be

The target is not a new framework beside the existing one. The repository already holds most of the
capability the 44 phases describe, spread over 51 packages and 834 kLOC; what it does not hold is a
**coherent public surface and a per-stage rule about what must be checked before a number is
believed**. That is the gap this program closes, and it is the same gap
[the public-namespace decision](../architecture/public_namespace.md) already recorded for X17.

Two consequences, both already repository rules:

- **Thin facades over real engines, never a second engine.** `pp.geometry` is a door onto
  `pinneapple_core.geometry` and `pinneapple_design.geometry`; it is not a new geometry kernel.
  A namespace that would need its own implementation is a signal that the phase is not ready.
- **A phase is done when its evidence settles it**, not when the class exists. `status.json` encodes
  this: `complete` is refused while any recorded criterion is unverified, and refused while a
  dependency has not started.

## What the audit found

Method: run the suite, read the registries the repository already maintains about itself, and check
every claim against a command's output. Nothing here is estimated.

**The library is much larger than its public surface suggests.** 51 `pinneapple*` packages, 23 067
Python files, 1187 test files. `docs/validation_status.md` (a scan, not a claim) counts **129
validated methods, 84 tested without a reference comparison, and 6 untested** across solvers,
training methods, equations and problems. "Tested" is not "validated" and the catalog is the only
thing allowed to use the second word.

**The public namespace is the real gap.** Of the 31 namespaces the program targets, most do not
exist as `pinneapple.*` submodules at all: `domain`, `geometry`, `mesh`, `problem`, `equations`,
`materials`, `fluids`, `dataset`, `training`, `losses`, `multiphysics`, `components`, `system`,
`twin`, `visualize`, `report`, `compute`, `deploy`, `discover`. What exists under other names is
real (`pp.solve`, `pp.compare`, `pp.validate`, `pp.design`, `pp.physics`, `pp.data`, `pp.viz`,
`pp.analysis`, `pp.artifact`, `pp.experiments`, `pp.registry`, `pp.decide`). The work is therefore
mostly *naming and binding*, not building.

**The foundation for the shared contracts already exists**, which is why the program does not start
from zero:

| Contract the roadmap asks for | Where it already is |
|---|---|
| One definition per physical concept (domain, geometry, material, field, parameter, equation) | `pinneapple_core.ontology` (13 pydantic models, `extra="forbid"`, units on every property) |
| Geometry, mesh, field and operators on one vocabulary | `pinneapple_core.{domain,geometry,mesh,field,operators}` |
| A result container that carries what reproduced it | `pinneapple_core.artifact` (`.ppx`: manifest, sha256 per member, provenance, reproduction) |
| One registry protocol for every extensible object | `pinneapple_core.registry` (ten kinds, wrong-type rejected at registration) |
| Reproducibility: seeds, environment fingerprint, run-twice measurement | `pinneapple_core.reproducibility` |
| What is validated, against which reference | `pinneapple_catalog.methods` + `method_status.json` |
| Licence and applicability gates over external data and models | `pinneapple_catalog.resources`, `pinneapple_catalog.stages` |
| A trust verdict with an evidence dossier | `pinneapple_veriphysics.{validation_case,dossier,validated_domain,surrogate_gates}` |

**The test baseline is not clean, and the file says so.** The must-pass core
(`tests/test_public_api.py`, `tests/test_manufactured_solutions.py`) passes — 40 tests. The full
suite **cannot be collected in one command**: three pre-existing errors abort collection (two
duplicate test module basenames, one import error). Until that is fixed, the baseline is a
per-directory or `--continue-on-collection-errors` run, and no phase may claim a full-suite pass.

**Lint debt is recorded, not hidden**: 21 339 findings across 1781 files, tracked per
`(file, rule)` in `docs/dev/lint_debt.json`, with `scripts/lint_debt.py --check` as the ratchet. New
code must not add to it.

**Two guards were already broken, and both had stopped reporting.** `tests/test_public_namespace.py`
— the test that is supposed to fail the day a namespace is added, so the target map and the code
move together — was **failing on `origin/main`**: `pp.physics`, `pp.surrogate` and `pp.analysis` had
been resolving for months while `docs/architecture/public_namespace.md` still called them missing. It
is fixed in the same change that added the four new namespaces. Separately,
`scripts/check_generated.py --skip-docs` reports **GENERATED FAIL, 4 of 5 steps**: the Hub index, the
Flow coverage, the examples-as-flows and the Studio coverage gates are all red before any of this
work, and the Studio step alone names over 2 100 public symbols with no smoke run or stated reason.
That is a backlog, not a regression — but it means "the generated gate passes" cannot be a criterion
for any phase until it is dealt with.

**A mandatory test that skips is not a passing test.** PR #3547's DXF tests skip on a bare
interpreter because `ezdxf` is not in the dependency floor; with it on the path, 4 of 4 pass and a
fifth in the CAD quality file does too. A suite that reads green because the dependency is absent is
exactly what phase 18's blocking rule has to prevent, so the status file records the skip as a
blocked leg, not a pass.

## The dependency graph

Solid arrows are hard dependencies: the phase cannot be verified before the one it points at.

```
01 audit
 └─> 02 domain ─┬─> 03 geometry ──> 04 mesh ──┐
                ├─> 05 problem ───────────────┴─> 06 solver API ─┬─> 07 OpenFOAM/FEniCSx/CalculiX
                └─> 34 knowledge                                 ├─> 33 multiphysics coupling
                                                                 ├─> 18 veriphysics ─┬─> 19 external adapter
08 numerics ──> 13 architecture registry                         │                   ├─> 41 asset registry
                    │                                            │                   ├─> 43 metrology
06 ──> 10 dataset ──┼─> 12 surrogate ──> 14 benchmark            │                   └─> 30 report
   │                │        │                                  │
   │                │        ├─> 15 AutoSurrogate/HPO            └─> 09 solver selection
   │                │        └─> 20 UQ ──> 21 calibration
   │                └─> 17 splitting
   ├─> 11 factory ──┼─> 35 design space ──> 36 active learning
   │                └─> 37 orchestration ──> 38 distributed compute
   ├─> 16 losses
   └─> 22 inverse ──> 23 inverse-method selection ──> 24 inverse design
10,22 ──> 44 discovery
12,20,22 ──> 25 twin ──┬─> 26 assimilation
                       └─> 27 hierarchical twins (with 33)
04,10 ──> 28 visualization ──> 29 Blender/Three.js
31 registry ──> 39 lifecycle ──> 40 deployment
32 Studio depends on 06,12,18,28,30
42 components depends on 04,05,34
```

The graph is enforced, not drawn: `--check` rejects a cycle, a dangling dependency, and a phase that
claims `complete` on top of a dependency that has not started.

**Order of work.** Foundations first — 01, 02, 05, 08, 13, 18, 41 — because every vertical slice
below crosses all of them. Then the slices, because a slice that runs end to end exposes the
integration failures that the per-phase view hides. Phases are not worked in numerical order.

## Vertical slices, and which are runnable today

| Slice | Path | Status at the audit |
|---|---|---|
| **A** | 1D domain → solver → dataset → surrogate → VeriPhysics → report | The closest to running: `pp.solve` with `analytic`/`fem`, `pp.compare`, `pinneapple_veriphysics`, `pinneapple_autolab.study.report` all exist and are tested separately |
| **B** | 2D geometry → mesh → FEM/FVM → surrogate benchmark → UQ → visualization | Mesh generation and `fieldbench` exist; the UQ leg is untested against a coverage reference |
| **C** | 3D CAD → mesh → external solver → dataset → surrogate → inverse → twin | Blocked on an installed external solver in the gate environment |
| **D** | External model → VeriPhysics adapter → UQ calibration → report | Partially: `pp.validate` accepts PyTorch/ONNX/callable; object-oriented and black-box families are unverified |
| **E** | Components → multiphysics coupling → hierarchical twin | Foundations exist (`cosimulation`, `process_components`); no conservation test at a non-matching interface |
| **F** | Parametric geometry → active learning → multi-fidelity → optimization → validated design | `pinneapple_autolab` covers most of it; the loop-leak test does not exist |

A slice is the unit of "runs", not of "done": each slice updates the criteria of every phase it
crosses, and a phase can only reach `complete` when every slice that touches it is green.

## What "done" means here

From the program's definition of done, cut to what a reviewer can check:

1. The public API is reachable and documented in the namespace it claims.
2. Applicable tests have been **executed** in this session, with the command in the evidence field.
3. Numerical results are compared with an independent reference — and `pinneapple_catalog` decides
   whether that counts as validated.
4. Required benchmark artifacts exist, are reproducible from a seed, and record the machine.
5. Failure paths are exercised: a missing backend returns BLOCKED, never a fabricated pass.
6. No existing functionality regressed (the must-pass core stays green).
7. Known limitations are written down where a user will meet them.

A phase may be `partially_complete` when an external dependency prevents verification. It may not be
reported as complete. `status.json` refuses that entry.

## How a phase is worked

1. **Reuse before creating.** The repository has 2 111 open issues; search them for the phase before
   opening anything. A phase usually maps onto existing epics (`docs/backlog.md` is the snapshot).
2. **One branch per phase or per slice**, never one enormous pull request for the platform.
3. **Local gate only.** GitHub Actions is not used for this work:
   `scripts/local_gate.sh` (ruff on the diff, pytest on the touched test files, the structural
   checks) plus a `changelog.d/<slug>.<category>.md` fragment for a user-visible change.
4. **Evidence into `status.json`**, in the same pull request as the code that earns it — the test id,
   the artifact, or the command and its output. A verified criterion with no evidence is rejected by
   the gate.
5. **Report at the end of the batch**: what closed, what was attempted and blocked, and why. A
   blocked phase keeps its issue open with the blocker named.

## Decisions that are still open

- **`pp.fluids`, `pp.components`, `pp.system`** have no obvious single backing implementation; each
  needs a decision about which existing package is the engine before a facade is written.
- **`pp.report`** is split between `pinneapple_veriphysics.dossier` (evidence, HTML) and
  `pinneapple_autolab.study.report` (study, PDF). Which one owns the namespace is a real choice.
- **MQTT / OPC UA** (phase 26) are not in the dependency floor; adopting or declaring them absent is
  a licensing and maintenance decision, not a coding one.
