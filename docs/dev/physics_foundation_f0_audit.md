# F0 — Physics foundation audit
Baseline: dc5be266dc82e6a05f23fe88e9366200a31ff81c (PR #3344). Related #3319–#3343.
This is a source-based partial audit, not fresh execution evidence.

## Existing ownership and migration
| Capability | Existing owner | Migration |
|---|---|---|
| Equation/method metadata | pinneapple_catalog/methods.py | Preserve E/S/T/P IDs, references and historical status; add canonical descriptors |
| Problem IR | pinneapple_physics/physical_problem.py | Extend through adapters, preserve fingerprint and conditions |
| PDE presets | pinneapple_physics/pde_environment/presets/registry.py | Retain factory names and parameters; reconcile uncatalogued registrations |
| Symbolic PDE | pinneapple_physics.symbolic_pde | Reuse symbolic backend; audit expression safety |
| Solver dispatch | pinneapple_physics/solving.py | Reuse register_method, analytic_for, Solution; do not infer compatibility from names |
| Industrial components | pinneapple_presets/registry.py | Preserve native run/card/validate contract; adapt to typed ports |
| Neural models | pinneapple_neural.architectures.ModelRegistry | Reuse list/build and checkpoint loading |
| Geometry | pinneapple_design.geometry | Reuse CAD/mesh adapters; audit parameter and boundary tagging |
| Inverse | pinneapple_analysis.inverse_problems | Reuse inverse solver, EKI, sensitivity and identifiability |
| Twin | pinneapple_systems.digital_twin | Reuse runtime and sensor integration |
| Co-simulation | pinneapple_systems.cosimulation | Reuse graph/engine; verify interface conservation |
| Evidence | pinneapple_veriphysics | Reuse ledger, validation_case, contracts, surrogate_gates, validated_domain, domain_expansion |
| Persistence | pinneapple_lab | Reuse Solution.to_experiment and manifests; audit other stores |

Catalog contains 73 equation entries, 50 solver entries and 24 training entries. These are catalog entries, not counts of distinct implementations or validated methods.
Industrial registry has 15 built-ins: water_hammer_valve_closure, water_distribution_network, plate_fin_heatsink_forced, power_pcb_junction, steel_footbridge_pedestrian, shell_tube_cooler, steam_pipe_insulation, pressure_vessel_asme, pump_npsh_cavitation, airfoil_section_re4e6, spm_servo_motor, ipm_traction_motor, eddy_current_skin_inspection, pipe_bend_erosion, bolted_joint_preload.

## Compatibility rules from solving.py
- analytic: only when analytic_for(problem) matches; not evidence of execution.
- exact: requires user callable fn.
- reference: requires configured reference solver and full coordinate-grid output.
- fem: steady Poisson/Laplace on box with Dirichlet conditions, 1D/2D/3D; other conditions not presumed supported.
- external: requires runner callable returning coordinate grid and fields.
- pinn: registered method; residual/compiler, model and conditions must be compatible.
- industrial presets: native run contract, not automatically compatible with pp.solve.
- Unknown combinations remain unknown, not approved.

## VeriPhysics audit
Package exports decision records, ledger, validation lab, validation case/dossier, surrogate gates, model adapters, history/validated domain, thermodynamics, constitutive checks, contracts, domain expansion, multiscale checks. Preserve these; add dependency graph and entity-specific protocols as adapters after detailed inspection. Historical method_status is based on test-source probes, not a fresh test run.
Important namespace collision: pp.verify already refers to the decision layer; do not repurpose it silently. Use explicit physics/veriphysics namespace and compatibility tests.

## Reproducible source census
Run from checkout:
```sh
python scripts/audit_physics_foundation.py --root . --output /tmp/physics-source-inventory.json
```
The scanner lists tracked Python/notebook files, AST definitions, decorators, hashes, parse errors and revision. It is a discovery tool, not semantic classification. Review uncatalogued symbols, non-Python sources, notebook magics, submodules, aliases and optional dependency failures. Record source path/symbol, equation IDs, inputs/outputs, units, assumptions, backend requirements and evidence for each reviewed item.

## F0 exit gate
- [ ] Run census on clean checkout and review all gaps.
- [ ] Reconcile catalog with live registries and uncatalogued implementations.
- [ ] Inspect each backend and produce explicit per-problem compatibility evidence.
- [ ] Audit VeriPhysics internals, persistence and existing issue overlap.
- [ ] Execute regression and compatibility tests; record actual results.
- [x] Initial ownership and non-destructive migration strategy documented.
No existing API is removed or replaced in this phase. Do not close F0 before remaining gates are met.
