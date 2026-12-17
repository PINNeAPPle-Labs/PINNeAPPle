---
name: pinneapple-discover
description: Discover supported Physics AI workflows in PINNeAPPle and choose a solver, pretrained model, architecture, dataset, or reference example. Use for new engineering problems, CFD surrogate selection, model/data shape routing, or questions about what the installed library supports.
license: Apache-2.0
---

# pinneapple-discover

**Route** — the other foundational skills are `pinneapple-data`, `pinneapple-cfd`, `pinneapple-surrogate`, `pinneapple-pinn`, `pinneapple-veriphysics` and `pinneapple-digital-twin`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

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
