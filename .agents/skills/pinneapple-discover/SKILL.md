---
name: pinneapple-discover
description: Discover supported Physics AI workflows in PINNeAPPle and choose a solver, pretrained model, architecture, dataset, or reference example. Use for new engineering problems, CFD surrogate selection, model/data shape routing, or questions about what the installed library supports.
license: Apache-2.0
---

# pinneapple-discover

## Ground every claim

- Identify the installed PINNeAPPle version (e.g. `python -m pip show pinneapple`) and, if available, the source checkout and its commit (`git rev-parse HEAD`). The published wheel and development branch may differ.
- The paths below are discovery candidates relative to the **PINNeAPPle repository**, not the user's project or this installed skill folder. Locate the checkout (ask for its location if necessary); list/check each path with `git ls-files` or `test -f` and open it before citing it. For remote-only work, check the path at the corresponding Git ref using a repository tool. Never assert a path from memory.
- Read the current API signature, example and dependency requirements; confirm against the installed version with introspection or a bounded smoke run when possible. If the sources or runtime are unavailable, state what is unverified. Do not guess a method ID, model, data format, command, or result.
- Use the library's APIs and existing examples before writing new physics or training code. Do not run installations, downloads, external solvers, large training or live equipment actions without the user's authorization and appropriate resources. Report a blocker or out-of-scope request instead of silently substituting physics.

## Workflow

1. Establish the task: governing physics, geometry/topology, spatial dimension, steady/transient regime, boundary and initial conditions, material/flow parameters, available data, target quantities and units, intended decision, acceptance error and compute budget. Ask only for missing details that change the route.
2. Inspect capabilities: `pp.doctor(profile)`, `pp.list_presets()`, `pp.list_models()`, `pp.list_methods()`, `pp.zoo.list()`. Use `pp.recommend(problem_description)` and inspect its explanation; it is a matching aid, not proof of applicability. Read `pp.card(name)` for actual fields, inputs, solver/geometry requirements and a minimal program. If an existing zoo model fits, read its measured error, provenance, and validity bounds; run `pp.zoo.validate(name, inputs)` before using it.
3. Choose a candidate based on the representation, not a fashionable architecture:

| Data and task | First candidate to investigate |
|---|---|
| One forward calculation with a suitable solver | Classical solver or analytical reference; no training needed |
| Smooth PDE with known conditions, little/no labeled data | PINN, with independent solution/residual checks |
| Scalar engineering quantities from a finite design vector | GP/MLP or a simple regression baseline |
| Regular-grid field-to-field maps | FNO; compare with available baselines |
| Function-to-field pairs with coordinate queries | DeepONet, verify branch/trunk contract |
| Variable or unstructured mesh/geometry; surface or volume fields | MeshGraphNet or point/geometry-aware Transolver; verify coordinates, topology, masks and field locations |
| Fixed low-dimensional geometry family | POD + regression baseline before a complex mesh model |
| Transient fields, repeated rollout | Time/graph/operator model with trajectory-level validation and trust horizon |
| Turbulence, shocks, discontinuous materials without labels | Appropriate checked numerical solver/campaign first |

4. Route to a concrete path: data already available → `pinneapple-data` then `pinneapple-surrogate`; new solver simulations → `pinneapple-cfd`; physics-only solve → `pinneapple-pinn`; verification → `pinneapple-veriphysics`; live state/sensors → `pinneapple-digital-twin`. If these skills are not installed, use the verified repository guides instead.
5. If PINNeAPPle MCP is configured, inspect its exposed tools first (not every client or version exposes all tools). Use `capabilities`, `list_methods`, `describe_method`, `list_presets`, `zoo_list` as applicable. For actual runs, use documented `solve` or `benchmark`, poll `job_status` for job IDs, and retain evidence. Discovery alone is not a simulation run.

## Deliver

A short recommendation with alternatives and reasons; exact verified API and example path(s); required data shape and units; environment/solver prerequisites; planned split and baseline; acceptance and OOD checks; limitations and next action. Clearly label supported, experimental, blocked or not confirmed. Never label a feature or model validated merely because it appears in a registry.

## Repository references

- `AGENTS.md` — repository agent rules and supported API entry points.
- `START_HERE.md` — onboarding and environment limits.
- `docs/guides/choosing_a_method.md` — method decision table and benchmark qualifications.
- `docs/guides/neural_operators.md` — operator input contracts.
- `docs/guides/mcp_server.md` — MCP discovery and job lifecycle.
- `docs/api_stability.md` — core vs experimental policy.
- `src/pinneapple/__init__.py` — actual public exports.
