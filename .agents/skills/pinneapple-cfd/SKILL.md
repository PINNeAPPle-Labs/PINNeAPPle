---
name: pinneapple-cfd
description: Plan and run checked CFD/CAE solver workflows and simulation campaigns for PINNeAPPle surrogate training. Use for OpenFOAM, CAD-to-mesh and parameter sweeps, CFD reference data, aerodynamic fields, heat transfer, native or external solver availability, and FEM structural references.
license: Apache-2.0
---

# pinneapple-cfd

## Ground every claim

- Identify the installed PINNeAPPle version (e.g. `python -m pip show pinneapple`) and, if available, the source checkout and its commit (`git rev-parse HEAD`). The published wheel and development branch may differ.
- The paths below are discovery candidates relative to the **PINNeAPPle repository**, not the user's project or this installed skill folder. Locate the checkout (ask for its location if necessary); list/check each path with `git ls-files` or `test -f` and open it before citing it. For remote-only work, check the path at the corresponding Git ref using a repository tool. Never assert a path from memory.
- Read the current API signature, example and dependency requirements; confirm against the installed version with introspection or a bounded smoke run when possible. If the sources or runtime are unavailable, state what is unverified. Do not guess a method ID, model, data format, command, or result.
- Use the library's APIs and existing examples before writing new physics or training code. Do not run installations, downloads, external solvers, large training or live equipment actions without the user's authorization and appropriate resources. Report a blocker or out-of-scope request instead of silently substituting physics.

## Workflow

1. Identify geometry/mesh and units, physics and regime, boundary patch names, material/fluid properties, operating conditions, reference fidelity and outputs requested (surface/volume, node/cell, integrated/transient). Verify installed solver version and executable, mesh tools, licenses, compute and disk budget (e.g. `pp.doctor("cfd")` plus actual solver preflight). A Python library installation does not install every external solver.
2. Prefer a documented internal reference or preset when it answers the problem. For FreeCAD → OpenFOAM, inspect the supported `PipelineSpec`, `studies`, `run_pipeline` contracts and the verified guide. Never run a case with guessed patches or arbitrary geometry. Check solver type, discretization, turbulence/closure and time/data output options.
3. Validate geometry (units, watertightness, tags) and mesh quality, resolution and convergence; review inlet/outlet and wall conditions. Run a single small reference case first. Preserve deck/dictionaries, logs, mesh, case inputs and versions.
4. Check solver exit, converged residuals, mass/momentum/energy balance as applicable, physical ranges, Courant number and reference comparisons. Numerical convergence is not physical validation. Do not reuse partial/diverged or mislabeled runs as ground truth. Report mesh/time-step sensitivity when available.
5. For a supervised corpus, inspect the OpenFOAM parameter-campaign guide and example; define bounds and DOE, group independent cases, record provenance and solver status per case, resume only through the documented mechanism. Use the matching solver-specific guide for structural or other CAE workflows. Validate extracted fields and QoIs before training. Retain failed cases as traceable failures, not labels.
6. Route checked data to the data/surrogate skills and reserve independent solver runs for testing. Distinguish actual RANS/LES/FEM results from analytic, VLM, reduced or synthetic data. Refuse a full CFD/FEM claim if the installed backend, geometry, conditions or acceptance evidence are absent.

## Deliver

Case configuration and commands verified for the installed version; input assumptions and boundary mappings; run status and reference fidelity; mesh, solver and physics evidence; valid data/manifest paths and coverage; blockers and next step. Do not claim to have run CFD/CAE unless an actual run and its logs were inspected.

## Repository references

- `docs/guides/freecad_openfoam_pipelines.md` — checked CAD-to-CFD reference workflow.
- `docs/core_concepts/openfoam_campaigns.md` — campaign, workers and result contract.
- `examples/openfoam_campaign/README.md` — runnable campaign setup and commands.
- `docs/large-physics-models.md` — supported solver campaign scope and limitations.
- `docs/guides/crash_and_surface_benchmarks.md` — surface pressure and structural benchmark scope.
- `docs/program/walkthrough/README.md` — CAD, mesh and native solver prerequisites.
- `docs/guides/physics_checks_in_ci.md` — physics checks and rejection.
