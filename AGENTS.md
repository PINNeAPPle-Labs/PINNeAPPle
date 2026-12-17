# AGENTS.md

Guide for coding agents (Gemini CLI, Antigravity, Claude Code, Codex, Cursor, ...) working with or on PINNeAPPle.
Every Python block in this file is run by `tests/test_agents_md.py`; keep them short and correct.

For task-specific workflows (including model discovery, CFD/surrogate training and VeriPhysics), see the
[PINNeAPPle Agent Skills](.agents/skills/README.md). Load the relevant skill and confirm its paths and API against
the current checkout/installed version; use the MCP server if configured and the task calls for actual execution.
Six of them are general — setup, navigation, debugging, reporting, reproduction and review — and apply whatever the
physics; the rest are specialist. Every skill carries the same four evidence rules and a `**Route**` line naming the
skills to hand off to, and `tests/test_agent_skills.py` fails if either drifts.

## What PINNeAPPle is

A Physics AI library: one problem description (`pp.PhysicalProblem`) solved by physics-informed networks, neural
operators, graph networks or classical solvers (FDM, FEM, OpenFOAM, CalculiX bridges) through one call, and a trust
layer that checks every result against the physics (residuals, conservation, boundary conditions, references,
applicability) before anyone uses it.

## Install

```bash
pip install pinneapple                 # core: numpy, scipy, torch, sympy, matplotlib
pip install "pinneapple[cfd]"          # + geometry, meshing, 3-D viewing (OpenFOAM and CalculiX are separate installs)
pip install "pinneapple[enterprise]"   # + serving, signatures, the CI linter, the hub, the MCP server
pip install -e ".[dev]"                # from a checkout, with pytest and ruff
pinneapple doctor start                # what this machine still needs, with the fix per line
```

On Colab: the notebooks in [`notebooks/colab/`](notebooks/colab/README.md) install it in their first cell.

## Use these APIs first

| Task | API |
|---|---|
| Is this installation ready for the work intended (`start`, `cfd`, `research`, `enterprise`, `all`) | `pp.doctor(profile)` -> report with `ok`, one fix per missing item |
| Which preset, method and model for a problem described in a sentence (English or Portuguese), and why | `pp.recommend("...")` -> `Recommendation` (`.preset`, `.method`, `.model`, `.explain()`) |
| What a preset takes, what it gives back, and the smallest program that uses it | `pp.card(name)` -> `Card` (`.coordinates`, `.fields`, `.snippet`, `.requires`) |
| A project of the user's own, outside this repository (`plain` / `research` / `cfd`) | `pp.new("name", template=..., preset=...)`, `pinneapple new`; `pp.new` refuses to overwrite |
| Use a pre-trained, verified model or a dataset | `pp.zoo.list()`, `pp.zoo.load(name).predict(...)`, `pp.zoo.validate(name, inputs)`, `pp.datasets.load(name, split=...)`; fine-tune one on a small fraction of its data and compare it with the shipped model and a from-scratch one: `pp.zoo.finetune_recipe(name)` -> three test-split measurements and `claim()`, which refuses an unmet target ([docs](docs/guides/finetune_recipe.md)) |
| A solver's result or a public archive as *data*: one schema for any physics dataset (units, node/cell location, licence, SHA-256 of every input), the verification gates, the public dataset adapters, and a PINN vs FNO comparison at equal budget | `pinneapple_data.schema` (`PhysicsDataBundle`, `run_gates`, `cae.bundle_from_mesh` / `bundle_to_mesh` / `export_bundle`, `view.to_pyvista` / `save_series`, `physicsnemo.to_dict`), `pinneapple_data.datasets` (`catalog`, `pdebench`, `the_well`, `operator`), `pinneapple_data.graph`, `pinneapple_arena.bundle_bench` / `bundle_uq` / `serving_bench`, `pinneapple_veriphysics.surrogate_gates` ([docs](docs/dev/PHYSICS_AI_INTEROP.md)) |
| Find a ready-made tool, trained model, geometry, dataset, flow or example with code that runs; compose a custom tool from nodes | `pinneapple_hub.library.search(load_index(), q, kind=...)`, `pinneapple_hub.library.compose.compose({...})`; the Hub app `apps/hub` ([docs](docs/apps/hub.md)) |
| Describe a problem | `pp.PhysicalProblem.from_preset(name)`, `ProblemBuilder(...)...build()` + `pp.PhysicalProblem.from_pde_spec`, `pp.list_presets()` |
| Solve it | `pp.solve(problem, method, **options)`: `"pinn"`, `"fem"`, `"analytic"`, `"reference"`, `"exact"`, `"external"` (`pp.list_methods()`) |
| A preset whose boundaries are named geometry tags | `pp.solve(preset, method="pinn")` sends the preset's own box or cylinder (`pde_environment/presets/tag_geometry.py`, 32 of the 40 tagged presets) and records it in `Solution.info["geometry"]`; the other 8 describe a real airfoil/car body/furnace and still raise `TagConditionsUnresolved` |
| A structural crash (pole or barrier impact): explicit dynamics, plasticity, erosion, contact, energies, crashworthiness quantities | `pinneapple_simulation.numerical_solvers.crash_fem`: `CrashSolver(mesh, material=Material(rho, E, nu, yield_stress, hardening, erosion_strain), contact=RigidPole(radius, x0) | RigidWall(x0), fixed=..., initial_velocity=..., end_time=...)` -> `.run()` with `.qoi()`; the bumper-beam pole-impact coupon and its campaign: `crash_cases.bumper_beam_assembly(n_parts=3|6|12)`, `crash_cases.pole_impact(design, end_time=1e-3)`, `pinneapple_simulation.pipelines.pole_impact.build_pole_impact_dataset(n, out, parallel=7)` ([docs](docs/guides/crash_and_surface_benchmarks.md)) |
| Benchmark field surrogates over many geometries (surface pressure, crash displacement sequences): per-geometry relative L2 with bootstrap intervals, pooled R², paired significance, latency, tabular comparison | `pinneapple_arena.fieldbench`: `FieldSample`, `FieldDataset` (named splits, `hold_out_category`), `normalize_geometry`, `subsample_nodes`, `run_benchmark(specs, dataset)` -> leaderboard, `build_model_specs`, `PatchwiseProtocol`, `paired_bootstrap`, `benchmark_tabular(table)` / `feature_sensitivity(table)` ([docs](docs/guides/crash_and_surface_benchmarks.md)) |
| Train a Large Physics Model across a design space | `pp.lpm.families()`, `pp.lpm.architectures()`, `pp.lpm.fit(name, architecture=..., out_dir=...)`, `pp.lpm.problem(...)` and `pp.lpm.case(...)` for arbitrary caller-supplied 2-D/3-D field cases or `simulate(spec)` callbacks, `pp.lpm.generate_dataset`, `pp.lpm.benchmark`, `pp.lpm.load`, `pp.lpm.predict` and `pp.lpm.card` (native evidence, geometry-disjoint splits, SMART-inspired and optional PhysicsNeMo backbones; [guide](docs/guides/lpm_pipeline.md#train-an-lpm-with-the-high-level-api)) |
| Compare methods on the same points | `pp.compare(problem, methods, reference=...)` |
| Submit a surrogate to FluidsBench (AirfRANS, AhmedML, DrivAerML, DrivAerNet++, WindsorML): read the published contract and splits, verify the benchmark-owned scoring support, map native output onto its entities and declare the coverage, compute the published relative-L2 / composite reductions, write the schema-v3 result package and check its identities, decide submit / review | `pinneapple_arena.fluidsbench`: `Checkout.find()` → `dataset(id)` (`status`, `open_splits()`, `split_case_ids()`, `composite`, `digests()`), `load_support_release(manifest, case_set)`, `map_to_support(case, points=, fields=, method="identity"|"by_id"|"nearest"|"linear")`, `score_support`, `relative_l2_statistics` / `relative_l2_from_statistics`, `build_package` → `validate_package(..., run_official=True)`, `assess_submission`; `python -m pinneapple_arena.fluidsbench datasets\|dataset\|support\|validate` ([docs](docs/guides/fluidsbench.md), [example](examples/fluidsbench_airfrans/README.md)) |
| An AirfRANS submission to FluidsBench end to end | `pinneapple_simulation.pipelines.airfrans_benchmark`: `CampaignSpec` + `run_campaign(spec, workdir, submission_id=..., split_id=...)` (stages `prepare` / `train` / `predict` / `submit`), `extract_cases`, `point_features`, `TrainingSpec` / `train`, `predict_cases`, `write_entry`, `OfficialToolchain` (the benchmark's validate → evaluate → package → verify → validator), `cross_check_domain_metrics`; `python -m pinneapple_simulation.pipelines.airfrans_benchmark all spec.json work/dir` ([guide](docs/guides/airfrans_fluidsbench.md)) |
| Check a result | `pp.trust_card(grid, values, pde=..., dirichlet=..., reference=..., train_bounds=...)` (decision APPROVED / REVIEW / REJECT) |
| A use case, the evidence for it, its maturity on two axes, and the expert decision that signs it | `pinneapple_veriphysics`: `usecase.ValidationProfile` (decision, quantity, tolerance, consequence), `validation_case.ValidationCase.open(...)` + `.with_checks/.with_reference/.with_applicability/.with_review` -> `.assess()` (validated / review required / failed / unvalidated, with findings), `maturity.assess_maturity(facts)`, `dossier.ValidationDossier.from_case(case).write("case.html")`, `validation_case.ValidationRegistry` ([guide](docs/guides/validation_loop.md)) |
| Validate a model (zoo, PyTorch, ONNX, callable) | `pp.validate(model, problem, data=..., query=..., level="quick" / "standard" / "thorough")` (credibility per factor, decision pass / warn / fail; [docs](docs/guides/pp_validate.md)) |
| Validate an autoregressive rollout (trust horizon, drift, long-run statistics) | `pinneapple_analysis.validation.rollout.validate_rollout(pred, ndim, ref, long_ref=...)` or `pp.validate(step, {"rollout": {...}}, data=...)` ([docs](docs/guides/rollout_validation.md)) |
| Validate a trained PINN (fresh-point residual, failure modes, exact solutions) | `pinneapple_analysis.validation.pinn.validate_pinn(net, problem)` or `pp.validate(net, {"pinn": "burgers_1d"})`; `PINNMonitor` during training ([docs](docs/guides/pinn_validation.md)) |
| Physics checks during training (Lightning, the reference operator framework, Hugging Face) | `pinneapple_neural.callbacks.PhysicsMonitor(problem, reference=..., every=N)` with `PhysicsValidationCallback` / `the reference operator frameworkHook` / `PhysicsTrainerCallback` ([docs](docs/guides/training_callbacks.md)) |
| Worked validation examples per model family and physics | `examples/validation/NN_*.py` (`run(smoke=True)`), each ending in `pp.validate` + trust card + `pinneapple check` ([docs](docs/guides/validation_gallery.md)) |
| Deploy decision from your own checks | `pinneapple_analysis.trust.TrustReport`, `Check` |
| Which methods are validated | `pinneapple_catalog.validated_methods()`, `pinneapple_catalog.methods.method_status()` |
| Third-party physics-ML libraries: references (repository, licence with its source, citation, install) and run one through its own package with an honest status | `pinneapple_arena.external`: `MODELS_BY_SLUG[slug]`, `call_infer(slug)`, `run_benchmark(select_slugs(category=...))`, `licence_counts()`; `python -m pinneapple_arena.external --list` |
| Equal-budget benchmark | `pp.compare` with the same epochs / collocation / seeds per method (below); `pp.benchmark.run(...)` where installed |
| A field, a prediction against its reference, or a deformed shape on its mesh in an app | `pp.viz.field_view(mesh, fields, deform=..., markers=...)` + `pinneapple_analysis.validation.error_map.error_map(points, pred, ref, regions=...)`; page module `/shared/fieldview3d.js` ([docs](docs/core_concepts/studio.md)) |
| A twin or a result in Unity (3-D view, the field over the time steps, sensors), a Unity-authored scene given checked physics and exported as OpenUSD, or physics served to a running Unity client | `pinneapple_unity`: `export_for_unity(scene, folder)` (+ `verify_unity_folder`), `from_unity(folder)` → `apply_link` → `unity_to_usd(folder, out)`, `serve_bridge()` / `python -m pinneapple_unity serve` ([docs](docs/guides/unity_integration.md), [examples](examples/unity/README.md)) |
| Animations with synced charts | `pp.dashboard.Dashboard(...)`: `.to_png`, `.to_html`, `.to_video(gif=...)` |
| Lint results and models for physics in CI | `pinneapple check [paths]` (conservation, BCs, residual, units, OOD, regression; [docs](docs/guides/physics_checks_in_ci.md)) |
| Helpers that used to live in apps and examples | `pp.to_jsonable`, `pp.as_tensor`, `pp.dominant_frequency`, `pp.closed_form` (pipe flow, compressible, heat), `pp.uncertainty` (resampling, drift, tolerances), `pp.assess_drift`, `pp.propagate_tolerances`, `pp.score_against_reference`, `pp.excitation`, `pp.reporting.paperkit` ([inventory](docs/dev/LIBRARY_CONSOLIDATION.md)) |
| Electromagnetics: references, materials, solvers, physics checks of any field | `pp.em` (statics, waves, Mie, media, FEM), `pp.maxwell.maxwell_checks(grid, fields, ...)`, `pinneapple check` with `physics = "maxwell"`, `pp.em.verification.run()` ([docs](docs/guides/electromagnetics.md)) |
| Printed end-fire antennas with an external FEM solver (EMerge): limits, checks, runner, surrogates, DOE / NSGA-II / active learning | `pinneapple_simulation.electromagnetics.antenna`: `bounds.min_length(10, 2e9)`, `antenna_checks(row)`, `ava.layout(AVAParams(...))`, `runner.ava_simulator(dir).run(designs, freqs)`, `surrogates.lodo(table, target)`, `study.open_study(out)` / `study.package_study(dir, out)`, 3-D (balloon, near field, viewer, Blender) `study.render_3d({name: params}, out)` ([docs](docs/guides/antenna_design.md)) |
| Compact-range quiet zones by physical optics; periodic unit cells (Floquet, FNO vs Bayesian optimisation at equal budget) | `pinneapple_simulation.electromagnetics.reflector`: `CompactRange(...)`, `evaluate(cr)`, `study.validate(cr)`, `study.qz_study(cr, gains, sides, rolls, out)`; design against a spec (both polarisations, principal cuts, GP with 95 % coverage, design maps, Pareto front, smallest reflector verified by PO): `reflector.design.qz_report(cr, Spec(1.0, xpol_max_db=-25))`, `design.doe(...)`, `design.fit_qz_surrogate(table)`, `design.smallest_reflector(...)`, `design.run_design_study(...)`, `design.generic_2ghz()`; `pinneapple_simulation.electromagnetics.periodic`: `tcda.simulate(TCDACell(), freqs, scans)`, `benchmark.campaign`, `benchmark.fit_fno`, `benchmark.equal_budget` ([docs](docs/guides/compact_range.md), [docs](docs/guides/unit_cell_benchmark.md)) |
| An unstructured mesh of a primitive or a CAD / STL file: triangles (2-D), tetrahedra (3-D), prism layers at the walls, local refinement; the quality of every element (gmsh SICN and gamma, edge ratio), .msh / .vtu and a glTF quality view | `pinneapple_design.geometry.mesh.generate.generate_mesh(geometry, dimensions, h, refine=, boundary_layer=, out_dir=)`; outputs with units in its `X_OUTPUTS`; STL volumes through `mesher_3d.mesh_from_surface`; Flow node `geometry.unstructured_mesh` ([docs](docs/guides/mesh_generation.md)) |
| Heat and linear elasticity directly on an SDF, a voxel mask or an STL, no conforming mesh (immersed / finite cell, Q1-Q2 background grid, cut-cell quadrature, ghost-penalty stabilisation, Nitsche conditions; energy / equilibrium checks; measured against conforming FEM) | `pinneapple_simulation.immersed`: `Discretization(geometry, h, order)`, `solve_heat(disc, k, source, bcs=[Dirichlet, HeatFlux, HeatInput, Convection])`, `solve_elasticity(disc, E, nu, bcs=[Displacement, Traction, Pressure, Force])`, `transient.solve_transient_heat`, geometry `ball` / `cylinder` / CSG, `STLGeometry.from_file`, `VoxelGeometry`; `verification`, `compare`, `parts.study`; conforming reference `pinneapple_simulation.numerical_solvers.tet_fem`; Flow node `immersed.heat` ([docs](docs/guides/immersed_analysis.md)) |
| Electric machines: interior-PM FEA (torque, cogging, L_d/L_q, MTPA, losses) | `pinneapple_simulation.electromagnetics.machines`: `IPMMachine(prius_2004())`, `.operating_point(I_peak=, gamma=)`, `.mtpa(I)`, `.inductances(i_d, i_q)`, `.losses(rpm, i_d, i_q)`; drive: `machines.drive.FluxMap.from_fea(m, I_max)`, `Drive(fm, R, I_max, V_max).max_torque(w)` / `.operating_point(T, w)` / `.efficiency_map(...)`, `cycle_energy(drive, Vehicle(...), *wltc_class3b())`; verification `machines.verification.run()` ([docs](docs/guides/electromagnetics.md#interior-pm-traction-motor-the-2004-toyota-prius)) |
| 3-D multiphysics motor design without FEA at search time: axial thermal resolution, skew, magnet-temperature coupling, a pretrained surrogate and a constrained NSGA-II over it | `pinneapple_simulation.electromagnetics.machines.motor3d`: `Motor3DDesign.from_vector(x)`, `dataset.build_dataset(1200)`, `MotorSurrogate3D.train(ds)` → `.save(dir)` / `MotorSurrogate3D.load_pretrained()`, `design_problem(surrogate=s)`, `optimize(problem, budget=4000)`, `verify_front(result, motor, 8)`, `workflow.run_workflow(out)` ([docs](docs/guides/motor3d_surrogate.md), [report](docs/reports/emotor3d/PINNeAPPle-EMotor3D-Surrogates.pdf)) |
| 3-D magnetostatics and eddy currents on edge (Nedelec) elements: nonlinear B-H by Newton, energy and co-energy, GetDP as the reference on the same gmsh mesh | `pinneapple_simulation.electromagnetics.fem3d`: `solve_magnetostatic(mesh, nu, J=, Br=, nonlinear={tag: curve})`, `solve_eddy(mesh, nu, sigma, omega, J)`, `box_mesh` / `read_msh22`, `sphere.SphereCase` + `mesh_sphere` + `solve_native`, `getdp3d.sphere(msh, case)`; Flow node `em.edge3d_verification` ([docs](docs/guides/electromagnetics.md#3-d-edge-elements-the-solver-path-for-3-d-machines)) |
| Skew and end effects of a PM machine in 3-D against multi-slice 2-D (cogging, same mesh for every angle and skew) | `pinneapple_simulation.electromagnetics.machines3d`: `SPM3D(SPMMachine(...), n_theta=720, stack_layers=6, end_length=0.02, end_layers=1)`, `.cogging(thetas, step_skew(...))`, `.multislice(...)`, `skew.skew_study(model, totals, checkpoint=...)`; Flow node `em.spm_skew_3d` ([docs](docs/guides/electromagnetics.md#3-d-skew-cogging-in-3-d-against-multi-slice-2-d)) |
| The same machine at load: the stranded armature current as a second source beside the magnets, the torque curve and its ripple in 3-D against multi-slice 2-D | `pinneapple_simulation.electromagnetics.machines3d`: `SPM3D.current_density(currents)`, `.solve(theta, skew, currents=)`, `.torque_series(thetas, skew, currents_of=)`, `.multislice(..., currents_of=)`, `load.load_study(model, totals, thetas=, currents_of=, checkpoint=)` ([docs](docs/guides/electromagnetics.md#3-d-at-load-the-armature-current-against-multi-slice-2-d)) |
| 3-D eddy currents against a measured benchmark (TEAM problem 7) and the end effects of a PM machine against L/D | `pinneapple_simulation.electromagnetics.fem3d.team7`: `mesh_team7(path, h_plate=)`, `run(msh, freqs=(50, 200))` (`solve_eddy` with the tree gauge, PARDISO LDL^T and refinement), `MEASURED`, `compare`; `machines3d.endeffects`: `end_effect_study(machine, ratios)`, `search_coil_linkage(model, sol)`; Flow nodes `em.team7`, `em.spm_end_effects_3d` ([docs](docs/guides/electromagnetics.md#3-d-eddy-currents-team-problem-7-against-its-measurements)) |
| Magnet eddy loss against segmentation in 3-D, and an axial-flux PM machine (single or double rotor) in 3-D against quasi-3D | `pinneapple_simulation.electromagnetics.machines3d.magnet_loss`: `segmentation_study(width, length, thickness, sigma, B, segments, freqs)`, `plate_loss` / `strip_loss` (closed form, 2-D); `machines3d.afpm`: `AFPM3D(AFPMMachine(topology="single" or "double_rotor"), edges="fraction")` (tooth edges on node planes, magnet edges as shares of the cells they cut, the rotor turned by any angle; the default `"cell"` moves them in whole grid steps), `.cogging(thetas)`, `.tooth_linkage(sol)`, `.quasi3d_models(n)`; Flow nodes `em.magnet_eddy_segmentation`, `em.afpm_quasi3d` ([docs](docs/guides/electromagnetics.md#3-d-axial-flux-machine-quasi-3d-against-full-3-d)) |
| Surrogates of an axial-flux PM machine checked in 3-D, with calibrated uncertainty, physics checks and an evidence ledger | `pinneapple_simulation.electromagnetics.machines3d.afpm_surrogate`: `simulator()`, `space()` and `run(params)` for `pinneapple_autolab.study` (`plan_doe`, `run_campaign`, `build_dataset`, `benchmark`), `physics_checks(measured_ratios)`, `certify(board, ds, target, ledger=EvidenceLedger())` (trust decision + VeriPhysics ledger); `examples/electrodynamics/25_afpm_surrogates.py` ([docs](docs/guides/electromagnetics.md#3-d-axial-flux-machine-surrogates-with-calibrated-uncertainty-and-physics-checks)) |
| Run FreeCAD / CfdOF / OpenFOAM / ParaView and keep the evidence | `pinneapple_tools.automation`: `Workflow.load(...)`, `Runner(wf, folder, inputs).run(approve=[...])`, `interpret(task, catalog())` ([guide](docs/guides/engineering_gui_agent.md)) |
| A parametric FreeCAD model to a checked OpenFOAM result, headless and reproducible (patches by rule, snappyHexMesh, simpleFoam / pimpleFoam, passive scalar, sections, references); sweeps over the FreeCAD parameters (one process per case, resume) and a surrogate with held-out error | `pinneapple_simulation.pipelines.freecad_openfoam`: `PipelineSpec(..., template="pipe_bend")`, `run_pipeline(spec, folder, inputs)`, `studies.pipe_bend()` / `heated_pipe()` / `sphere()`, `Sweep(spec, doe(bounds, n), folder).run(parallel=2)`, `fit_surrogate(rows, inputs, outputs)`; Flow nodes `cfd.*` ([guide](docs/guides/freecad_openfoam_pipelines.md)) |
| 2-D incompressible flow without a mesh (vorticity on Lagrangian domains, viscosity as a drift): bodies that translate, rotate and hinge, a deploying spoiler, Cl/Cd/Cm, Strouhal, fields and wall Cp/Cf | `pinneapple_simulation.vortex_domains`: `VVD2D(Assembly([...]), VVDConfig(re, u_inf, t_end))`, `Domains`, `cylinder` / `naca0012` / `plate` / `deploying_spoiler`, `SourceSheet` + `vorticity_flux`, `run_study(cylinder_case(re=40))` -> coefficients + physics checks, `naca0012_spoiler_case()`, `grid_field` / `surface_pressure` / `streamlines`, `verification.run()` ([docs](docs/guides/vortex_domains.md); no slip is **not** enforced yet, so the drag comes out low) |
| Flight dynamics: 6-DOF aircraft on the vortex lattice, MIL-F-8785C turbulence, take-off, gust encounters, animated 3-D scenes | `pinneapple_simulation.flight`: `catalog.build("a320")`, `trim(ac, V, h)`, `stability_derivatives`, `simulate_takeoff(ac)` + `takeoff_metrics` + `raymer_takeoff`, `turbulence_encounter(ac, V, h, turbulence_spec(h, "severe"))`, `pratt_check`, `visuals.flight_scene(ac, hist, wind=...)`, `verification.run()` ([docs](docs/guides/flight_dynamics.md)) |
| Control engineering on any model `dx/dt = f(x, u, d, t)`: trim, linearisation, stability with doubling times, margins; actuators (rate limit, lag, delay, integrating) and what the controller commands; PID / cascade / state feedback; tuning (SIMC, IMC, Ziegler–Nichols, pole placement for unstable plants, LQR, optimisation) and robustness; submarine depth-keeping and ship stability | `pinneapple_systems.control`: `equilibrium`, `linearize`, `stability`, `loop_margins`, `step_metrics`, `Plant`, `Actuator`, `PID`, `simulate_loop`, `loop_eigenvalues`, `compare_architectures`, `place_pid_second_order`, `lqr`, `tune_by_optimization`, `robustness`; `control.cartpole.cartpole_study()` (swing-up + LQR + push); `pinneapple_simulation.naval`: `depth_study()`, `SubmarineDepth`, `initial_stability`; Flow nodes `control.cartpole`, `control.linear_analysis`, `control.pid_tuning`, `naval.submarine_depth`, `naval.ship_stability` ([docs](docs/guides/control_engineering.md)) |
| Interlocking-brick builds: statics with stud clutch, Newton replay, self-modifying search | `pinneapple_design.bricks`: `Assembly`, `analyse_assembly`, `CantileverGoal` / `BridgeGoal` / `TowerGoal`, `evolve`, `surrogate_search`, `compare`, `visuals` ([docs](docs/guides/interlocking_bricks.md)) |
| A problem in words to the study pipeline it needs: physics confirmed, 3-D, mesh, what the user already has, solver and cost per run, sweep or surrogate, architecture, dataset recipe, checks and views -- as a process diagram and as JSON | `pp.advise(text, answers=..., llm=False)`, `pinneapple_advisor.advise(...)` -> `StudyPlan` (`.stages`, `.decisions`, `.total_estimate()`, `.diagram("mermaid" | "svg" | "html" | "markdown")`, `.json()`, `.write(dir)`); `python -m pinneapple_advisor`; Flow node `advisor.pipeline` ([docs](docs/guides/pipeline_advisor.md)) |
| A plain-language goal to a verified, buildable design (or the questions it needs, or a refusal saying what is missing) | `pp.design(text, answers=..., out_dir=...)`, `pinneapple design "<goal>"`, MCP `design`; templates in `pinneapple_design.intent` ([docs](docs/guides/design_from_intent.md)) |
| Requirements in words to a real B-rep CAD part, the model never writing geometry: a validated IR of eighteen operations (including `sweep` along a polyline or helix, `loft`, and `mate` between components), the kernel's measurements, the gate's decision, the repair loop, and variants at no further model cost | `pp.generate_part(requirements, llm=..., variants=..., out_dir=...)` -> `GenerationResult` (`.summary()`, `.verdict.to_dict()`, `.attempts`, `.variants`, `.missing`, `.artifacts`); stages `pinneapple_design.generative`: `GeometrySpec.from_dict`, `compile_spec`, `geometry_gate`, `sample_variants`, `generate_variants`, `export_build` ([docs](docs/guides/generative_cad.md)) |
| A technical drawing (DXF) as a specification: measured before it is believed, its contour extruded, its own dimensions the constraints the gate then checks | `pinneapple_design.generative.drawing`: `spec_from_dxf(path, thickness_mm=...)` -> `DrawingSpec` (`.spec`, `.facts`, `.check`, `.thickness_source`), `read_contour` |
| A generation queued instead of served inside a request (it costs a model call and tens of seconds of kernel), with variants that reuse the approved specification and call no model | `pinneapple_design.generative.jobs`: `enqueue` / `enqueue_variants` / `drain` / `status` / `listing` / `artifact_path`; worker `python -m pinneapple_design.generative.jobs`; Studio routes `POST /v1/cad/generate`, `POST /v1/cad/variants`, `GET /v1/cad/jobs/{id}`, `GET /v1/cad/artifacts/{id}/{name}` |
| A problem described in words to a **simulation or Physics AI study** that runs, is checked and replays (or the questions it needs, or a refusal): typed contract with the provenance of every value, the fidelity ladder (closed form, solver, refinement, surrogate), the trust report's decision, and `contract.json` + `run.json` from which `replay` rebuilds it without an agent | `pp.study(text, mode="simulation" \| "physics_ai", answers=..., out_dir=...)`, `pp.compile_study(text)`, `pinneapple_intent.run_study(contract)`, `pinneapple_intent.replay(run_dir)`; families in `pinneapple_intent.families`, Flow nodes `intent.compile` / `intent.study` ([docs](docs/guides/intent_to_study.md)) |
| A rover mission in plain language: drive, get stuck, learn the soil from the wheels, replan with the learned risk, verify (multibody VIPER, several soils, Wong-Reece, EKF, risk-aware routes, trust report, Cycles renders) | `pinneapple_simulation.rover.autolab`: `RoverMission(demo_site(), text).run(out_dir)`, `SoilBelief`, `RiskPlanner`, `grade_table`, `compare_contact_models`; `VehicleSimulator(model, terrain, [soils], soil_map=...).run(route=..., stop=...)`; Flow node `rover.learn_planet` ([docs](docs/guides/rover_learns_the_planet.md)) |
| Why a design needs each of its elements, computed (naive concept -> failure mode with its mechanism and numbers -> countermeasure -> check again), for any scale | `pinneapple_reason`: `reason(*cases.roof())`, `chain.explain()`, `write_report(chain, out)`, `LIBRARY.mode(name).evaluate(params)`, `register_mode` / `register_countermeasure`; MCP `reason`; Flow nodes `reason.*` ([docs](docs/guides/chain_of_whys.md)) |
| A mission in plain language planned and run through controlled library tools, with evidence and a trust report (board cooling: learn the temperature field, optimise a heat sink + fans, verify on physics) | `pinneapple_autolab` (`Tool`, `Toolbox`, `TemplatePlanner`, `LLMPlanner`, `execute`), `pinneapple_design.thermal.board_cooling.run_mission(text, out_dir=...)`; a twin that tells a changed process from a wrong sensor from a model out of its domain (confusion matrix on controlled cases): `pinneapple_systems.digital_twin.pipe_loop.run_mission(out_dir=...)`; Flow nodes `autolab.board_cooling`, `autolab.pipe_twin` ([docs](docs/guides/autonomous_physics_lab.md)) |
| Forecast a noisy or near-random series without fooling yourself (predictability first, purged walk-forward, untouched test, DM tests) | `pinneapple_systems.time_series.predictability.predictability_report(y)`, `pinneapple_systems.time_series.forecast_lab` (`study.run_zoo(data, specs, Protocol(horizons))`, `presets.case(name)`) ([docs](docs/guides/near_random_forecasting.md)) |
| Every public class and function as a tool (executable / composite / reference, with the reason), its form, status from the tests, Portuguese prose, tasks / areas / products; the gallery of examples, reproductions and apps with what each needs here; run either as a sandboxed job | `pinneapple_studio`: `catalog.load()`, `search.Index(cat).search(q, category=, area=)`, `gallery.load()`, `runner.queue().submit("tool" \| "gallery", ...)`, `api.router()`; `pinneapple studio` ([docs](docs/guides/studio.md)) |
| A problem description to a runnable flow of library calls (node graph, GUI or headless) | `pinneapple_flow.plan(text)`, `pinneapple_flow.run(flow)`, `python -m pinneapple_flow run flow.json` / `studio`; equations as safe text `pinneapple_physics.symbolic_pde.text.parse_system`, any parsed system by finite differences `pinneapple_simulation.numerical_solvers.symbolic_fd.solve_fd` ([schema](docs/guides/flow_schema.md), [app](apps/flow_studio/README.md)) |
| Predict El Niño: ENSO data (OISST, WOD thermocline, ERA5), recharge / delayed oscillators, an intermediate coupled model with checks against theory, PINNs, LIM / CNN, EnKF, the forecast_lab protocol | `pinneapple_systems.time_series.enso`: `dataset.build_dataset()`, `dataset.to_series(ds)`, `study.protocol(ds.months)`, `study.run_model(name, data, prot)`, `pipeline.solver_checks()` ([docs](docs/guides/enso_forecasting.md)) |
| Football physics on public data (SkillCorner, Metrica, StatsBomb 360): ball-flight ODE and inverse problem with UQ, a gravity audit of tracking data, Spearman pitch control fitted by likelihood, Kalman-RTS kinematics and metabolic power, trajectory prediction with physical limits, xG features; each against data-only baselines at equal data | `pinneapple_systems.sports.football`: `ball.fit_flight(t, xyz, "drag")`, `ball_study.gravity_audit(flights)`, `pitch_control.control_probability(...)` / `fit_params`, `kinematics.kalman_smooth(xy, dt)`, `kinematics.metabolic_power(v, a)`, `pc_study.compare`, `xg.compare`; data `data.metrica_match(1)`, `data.skillcorner_ball(id)`, `data.statsbomb_shots()`; Flow nodes `football.*` ([docs](docs/guides/football_physics.md)) |
| Derivative trees from one potential (thermodynamics, hyperelasticity, machines, mechanics): every property by differentiation, Legendre transforms with a convexity check, Maxwell relations, consistency of a model or table with one potential; potential-based surrogates (measured: less accurate than a direct surrogate on CO2 near Tc, but consistent) | `pp.potential`: `Potential(fn, vars, names=...)` / `Potential.from_sympy`, `tree(pot, depth, at=...)`, `legendre(pot, swap={"V": "p"}, conjugate_sign=-1, bounds=...)`, `convexity`, `maxwell_relations`, `consistency_check(model, "helmholtz_T_rho", at=...)`; adapters `thermo` (`ideal_gas`, `van_der_waals`, `peng_robinson`, `gibbs`), `hyperelastic.neo_hookean`, `mechanics.double_pendulum` / `hamiltonian`, `machines.machine_coenergy`; `surrogate.PotentialSurrogate` / `DirectSurrogate` / `fit`; Flow nodes `potential.*` ([docs](docs/guides/derivative_trees.md)) |
| Inverse design through a frozen neural surrogate of a closed-form model, every answer re-checked against the model (verification card + trust report); five worked cases | `pinneapple_design.surrogate_inverse`: `core.fit_surrogate(X, y, bounds, log_output=...)`, `core.descend(loss, x0, bounds=..., reparam="sigmoid")`, `core.VerificationCard(...).trust_report()`; cases `heatsink_fins`, `brake_rotor`, `transdermal_patch`, `suspension_arm`, `reflex_port` (`train_surrogate`, `optimize_design`, `verify_design`, `mesh`) |
| A ready-made industrial case (water hammer, pipe network, heat sink, power PCB, footbridge, ...): data sheet with sourced defaults, solve with your parameters, references with measured error, surrogate, inversion, optimisation | `pp.presets.names()`, `pp.presets.load(name).card()` / `.run(**params)` / `.run(fidelity="surrogate")` / `.validate()` / `.invert()` / `.optimize()`; `python -m pinneapple_presets list`; Flow node `preset.run` ([docs](docs/guides/industrial_presets.md)) |
| Science by area: an atlas of every area (available / partial / planned, pointing to the code that covers it) and experiments at academic or research level, theory or virtual bench, in 0D to 3D + time, each checked against cited references with a trust report and a Lab seal (electromagnetism first) | `pp.science.atlas()`, `pp.science.experiments(area=, level=, kind=, dim=)`, `pp.science.run(name, dim=...)` -> `Result` (`.comparisons`, `.trust`, `.save(dir)`), `pinneapple_science.em.fdtd_study.run_fdtd(FDTDConfig.from_dict({...}))`; `python -m pinneapple_science atlas \| list \| run \| report`; Flow nodes `science.run`, `science.atlas` ([docs](docs/guides/science.md)) |
| A speculative question turned into physics: what changed, which equations contain it, and the experiment that runs it; a proposal's epistemic class and six axes of evidence, two of which only a measurement or a build can fill | `pp.futures.ask("What if ...?")` -> `Brief` (`.stages()`, `.dependencies()`, `.run()`), `pp.futures.run(name, dim=, quick=)`, `pp.futures.names()`, `pp.futures.atlas()`, `pp.futures.validate()`, `pinneapple_futures.Scenario` / `Proposal` / `Input` / `Claim` / `Hypothesis`, `Assessment` on every result; `python -m pinneapple_futures atlas \| list \| run \| ask \| publish`; Flow nodes `futures.ask`, `futures.run`, `futures.atlas` ([docs](docs/guides/futures_lab.md)) |
| Record an experiment so the Lab, the site and the Flow Studio see it (manifest, A-F grade, next steps) | `with pinneapple_lab.experiment("name", title=..., domain=...) as ex:` + `ex.log_metric` / `ex.check` (figures saved with `savefig` are recorded); `python -m pinneapple_lab scaffold <name>`, `register <folder>`, `seal --explain <item>`; format `pinneapple_lab.manifest` ([docs](docs/guides/adding_an_experiment.md)) |
| A mission (objectives, limits, variables, simulation budget) on any simulator: plan, checked build, simulate, surrogates compared on held-out data, NSGA-II, triage (favourable / uncertain / out of domain), next simulation chosen by what is unknown, verified recommendation, ledger | `pinneapple_autolab`: `AutonomousLab(mission, simulator, folder).run()`, `Mission`, `Limit(lower_frac_of_baseline=...)`, `Simulator` / `FunctionSimulator`, `compare_models`, `ValidatedDomain`, `assess_candidates`, `choose_next`; racing-car OpenFOAM domain `domains.racecar.RaceCarAero`, `flagship_mission()`; driven by an agent: `agent.run_agent(text, simulator, folder, domain=racecar_domain())` (`provider="anthropic"` for an LLM), `agent.interpret_mission`, `agent.lab_toolbox`, `core.act`; dashboard `dashboard.build_dashboard(folder, out, replay=True)` / `dashboard.serve(folder, out)`, Flow node `autolab.aerodynamicist` ([docs](docs/guides/autonomous_lab.md)) |
| An end-to-end CFD surrogate study on any simulator, stage by stage: DOE with space-filling metrics and resumable, costed runs; grid convergence (GCI); dataset with a held-out region; surrogate families at equal budget with cross-conformal intervals, physics checks on predictions and a written selection rule; Sobol, NSGA-II, acquisition; amortised inverse (MDN); twin page; evidence report. Flagship: the Ahmed body in OpenFOAM vs Ahmed et al. (1984) | `pinneapple_autolab.study`: `campaign.plan_doe` / `run_campaign` / `cost_table`, `mesh_study.grid_convergence`, `dataset.build_dataset` + `region_split`, `benchmark.benchmark(ds, targets, field, physics=...)` -> `Board.select()`, `extras.sobol_on_surrogate` / `pareto_on_surrogate` / `acquire`, `twin.twin_payload` + `write_twin`, `report.write_report` / `evidence_package`; `pinneapple_analysis.inverse_problems.amortized.fit_mdn`; Ahmed: `pinneapple_autolab.domains.ahmed` (`AhmedAero`, `ahmed_cad`, `import_body`, `qa_checks`) and `.ahmed_study` (one call per stage); app `apps/ahmed_twin`; Flow nodes `study.*` ([docs](docs/guides/ahmed_body_end_to_end.md)) |
| Trust in a surrogate, measured rather than asserted: a reference simulation whose own discretisation error is quantified (mesh family, Richardson/GCI), model gates run on the prediction (accuracy, the declared boundary condition, the governing-equation residual), input sensitivity, an ensemble spread whose coverage is measured before it is presented as an interval, an evidence domain that answers *where* a prediction is supported, a new parameter opened with its own campaign instead of extrapolated, evidence added to a frozen model version, and the dossier that records it. Flagship: a NACA four-digit family in OpenFOAM | `pinneapple_autolab.domains.airfoil` (`AirfoilAero`, `MESH_LEVELS`, `sample_lattice`, `section_loop`) and `.airfoil_study` (`pod_basis`, `PodSurrogate`, `accuracy_metrics`, `calibration_metrics`, `split_by_design`); `pinneapple_simulation.numerical_solvers.airfoil2d` (`closed_loop`, `write_mesh`, `write_case_2d`, `run_case`, `check_mesh`, `read_coefficients`, `read_probes`); `pinneapple_veriphysics.validated_domain` (`ValidatedDomain` `assess` / `extend` / `prioritize`, `DomainPolicy`, `GeometryEvidence`), `.surrogate_gates` (`run_surrogate_gates`), `.validation_case` + `.dossier` (`ValidationCase`, `ModelVersion`, `ProblemRef`, `CheckVerdict`, `ReferenceComparison`, `UncertaintyEvidence`, `ValidationDossier.from_case`) | `examples/end_to_end/airfoil_trust/` ([README](examples/end_to_end/airfoil_trust/README.md), [video script](examples/end_to_end/airfoil_trust/VIDEO_SCRIPT.md)) |
| A case turned into a dataset with provenance, whatever the solver: CAD (the fitmesh template with its validity limits, exact volume, smallest feature, boundary patches and a point in the fluid) -> DOE (the study's own budget, space-filling, with coverage metrics) -> solver (any `Simulator`) -> dataset (`StudyDataset` + `DatasetSpec`) -> quality control (failed runs, residuals, mesh and GCI as `Check`s; a row without provenance, or a `REJECT`, stops the dataset) | `pinneapple_autolab.factory`: `run_factory(spec, simulator, out=..., geometry=TemplateGeometry("pipe_bend_90"), doe=MaximinDoe())`, `FactoryQc`, `StudyDatasetWriter`, `GivenDesigns`; the spec is the same `pinneapple_analysis.design_study.DesignStudy` that `run_study` runs; the product's pipe-erosion case (`factory.domains.pipe_erosion.spec()` / `.plan()` / `.run(out)`) stops at the solver and says why |
| Incompressible flow in a cavity: a differentiable PISO solver on GPU runtime (PICT), and a CPU vorticity-streamfunction engine for machines without one; the checks (continuity, lid, walls, Ghia et al. 1982 centreline) are the same for both | `pinneapple_simulation.external_solvers.pict`: `pict_availability()`, `CavityCase(nx, ny, Re)`, `wall_refined_grid(...)`, `run_cavity(case, config, engine="auto" / "pict" / "local")` -> `PICTResult` (`.component("u")`, `.to_upd()`, `.checks()`, `.engine`, `.layout`), `solve_cavity_local(case, LocalSolverConfig(...))`, `cavity_checks`, `validate()` ([docs](docs/core_concepts/pict_piso_solver.md)) |
| GPU kernels with a reverse-mode tape: zero-copy torch buffers, `warp.fem` weak forms whose error is measured, a differentiable rigid-body step checked against autograd | `pinneapple_tools.compute_backends`: `warp_available()`, `warp_device()`, `to_warp` / `to_torch`, `fem_poisson(res)`, `poisson_convergence((8, 16, 32))`, `WarpBackend(dim).gradients_against_torch()` ([docs](docs/core_concepts/warp_backend.md)) |
| Rigid bodies (sphere, box, capsule, cylinder, mesh; revolute and fixed joints) through the GPU vendor Newton's XPBD, semi-implicit, Featherstone and MuJoCo-Warp solvers, with closed-form checks before the solver is trusted | `pinneapple_simulation.external_solvers.newton_physics`: `RigidScene`, `simulate(scene, duration, dt)`, `RigidTrajectory` (`.energy()`, `.to_upd()`, `.to_rigid_body_state()`), `validate(solver)` ([docs](docs/core_concepts/newton_rigid_body.md)) |
| Results to a simulation platform (OpenUSD with fields, timeline, trust decision), the reference operator framework surrogates checked by PINNeAPPle, architecture figures | `pinneapple_tools.nvidia`: `omniverse.FieldStage(path).add_mesh(..., fields=, color_by=)`, `.add_time_samples`, `.set_trust`, `omniverse.validate_stage(path)`, `diagram.architecture_diagram(...)`; worked examples in `examples/nvidia` ([README](examples/nvidia/README.md)) |
| MuJoCo 4.0 physics: recorded trajectories exported as UPD, analytic checks, CPU thread-pool rollouts with per-environment randomisation, GPU rollouts through MJX, and robots on the same `run() -> RobotRun` interface as Newton | `pinneapple_simulation.external_solvers.mujoco`: `MuJoCoConfig`, `MuJoCoRunner(cfg, controller=...).simulate()` -> `MuJoCoTrajectory` (`.energy()`, `.body(name)`, `.to_upd()`), `validate(cases=...)` + `summary(rows)`, `BatchRunner(cfg, n_envs, seed).randomize(...)` / `.rollout()` / `.roll_loop()` / `.rollout_to_upd()`, `MuJoCoRobotSim.from_spec/from_mjcf/from_urdf`, `MJXParallelRunner`; `pip install "pinneapple[mujoco]"` ([docs](docs/guides/mujoco.md), [example](examples/mujoco/README.md)) |
| Synthetic physics data and checks for world models (Cosmos alternative): videos with exact labels, video physics checks, inspection samples as USD scene variations, robot camera data from the robot sim | `pinneapple_worldmodel.physical_world`: `dataset(n, seed)`, `physics_checks(video)`, `corrupt(video, kind)`, `WorldModel().fit(videos)`; `.inspection_data.inspection_sample(x, y, r)`; `.robot_perception.arm_motions(arm, n, seed)`, `write_motion_stage`, `camera_frames`, `perception_checks` |
| Chip-package thermal by condensation of repeated blocks (microbumps, TSVs): fine FV reference, Keff baseline, block Schur complements reused across identical blocks, reduced interfaces with an error estimate and refinement, nested condensation with memoised subtrees, learned block operators with verification, Craig-Bampton transient | `pinneapple_condense`: `package.uniform_package((nb, nb))`, `fv.solve_package(pkg)`, `substructure.Condensed(pkg, m).prepare().solve()` + `.observables` / `.recover(state, I, J)` / `.estimate` / `.refine`, `hierarchy.Hierarchy(pkg, m)`, `homogenize.solve_homogenized`, `learned.LearnedBlocks(stack).fit()` + `solve_adaptive`, `transient.CBTransient`; Flow node `condense.package_thermal` ([report](docs/research/physics_condensation.md)) |
| Does a learned thermal model (PINN, surrogate) know the physics beyond its loss: discrete residual, interface flux, boundary, energy, symmetry, scaling and causal interventions against an FV reference; scope, point sufficiency, informative points, architecture-vs-learned provenance | `pinneapple_analysis.validation.physics_learning`: `verify(model, case)` -> `VerificationReport` (`.findings`, `.failed`, `.out_of_scope`, `.trust`), `detection_study()`, `baselines`; cases in `physics_learning_cases` (`Section`, `defective_models`, `surrogate_model`, `pinn_model`); Flow node `analysis.physics_learning` ([report](docs/research/physics_condensation.md)) |
| Physics queries with a planner: `query(quantity, where, time, conditions, accuracy)` answered by the cheapest valid method (read a solved state, superposition, rigorous monotone bound, condensed solve, fine reference) with value, units, uncertainty, validity and provenance; stable physical references (`die@u,v[,w]`, `ubump[I,J]`, `interface:die/tim`, `lid:top`) | `pinneapple_query`: `Engine`, `Planner`, `Method`/`Offer`/`Answer`, `parse_ref`; chip package: `pinneapple_condense.query.package_engine(pkg)` then `eng.query("T", "die@0.5,0.5", conditions={"power": P}, accuracy=0.1)`; Flow node `query.package` ([report](docs/research/physics_condensation.md)) |
| Biology-informed modelling: SBML models as ODE systems (simulate, sensitivities, PINN problem, SBML export), identifiability before fitting, SBINN parameter inference, BINN term discovery in reaction-diffusion, nonlinear PK/PD and PBPK, excitable media (FitzHugh-Nagumo, Aliev-Panfilov) and activation maps, Windkessel-coupled aortic flow in OpenFOAM | `pinneapple_physics.biology`: `read_sbml(path)`, `biomodel(12)`, `ODESystem.simulate / sensitivities / to_problem_spec / forward_model / to_sbml`, `models.ultradian_glucose_insulin`, `models.pk_one_compartment_mm`, `models.minimal_pbpk`, `excitable.aliev_panfilov_2d`, `cell_migration`; `pinneapple_analysis.inverse_problems`: `ode_model.ODEForwardModel` + `identifiability.analyze_identifiability`, `sbinn.SBINN`, `binn.ReactionDiffusionBINN`, `activation_mapping.EikonalPINN`; `pinneapple_simulation.hemodynamics`: `Windkessel`, `split_rcr`, `aorta.setup_case` + `aorta.CoupledRun` ([docs](docs/guides/bio_informed.md)) |
| Conjunction screening and an ideal rocket nozzle in closed form | `pinneapple_physics.astro.conjunction.screen_cw_conjunction(n, state0, sigma_km=...)`, `collision_probability_2d`, `propagate_two_body_j2`; `pp.closed_form.rocket_nozzle.nozzle_performance(...)` |
| Does a design that passes at nominal still pass with its manufacturing tolerances (Monte Carlo p95, corner stack-up, six checks, decision) | `pinneapple_analysis.uncertainty.margin.margin_study(fn, nominal, tolerances, limit)`, `corner_stackup` |
| A river gauge as a digital twin (USGS data at run time, baseflow recession, sustained-departure alarm) | `pinneapple_systems.digital_twin.io.usgs.fetch_iv(site)`, `pinneapple_systems.digital_twin.recession.run_twin(timestamps, values)` |
| Everything from an agent tool call | the MCP server `pinneapple-mcp` ([docs](docs/guides/mcp_server.md)) |
| Coding and engineering agents on a local model (web app, VS Code, terminal), conversations kept for fine-tuning | `python -m pinneapple_llm.workbench serve --workspace <project>` (`doctor`, `eval`, `finetune`), `pinneapple_llm.workbench.Session` ([docs](docs/guides/agent_workbench.md)) |

Check the zoo before training a surrogate: a zoo model comes with its held-out errors, physics checks and validity
range. The geometry library (`pp.geometries`) is being added; use it once `hasattr(pp, "geometries")` is true.

### Pre-trained models and datasets

```python
import pinneapple as pp

print(pp.zoo.list(), pp.datasets.list())
model = pp.zoo.load("airfoil_cst_rans_mlp")           # weights checked against their SHA-256
naca2412 = dict(T0=0.169591, T1=0.144959, T2=0.131433, M0=0.024922, M1=0.071088, M2=0.058960)
out = model.predict(**naca2412, alpha_deg=[4.0])
print(out["Cl"], out["Cl_std"])                         # mean and ensemble spread (OpenFOAM: Cl 0.6625)
report = pp.zoo.validate("airfoil_cst_rans_mlp", inputs={**naca2412, "alpha_deg": [4.0]})
assert report.decisao == "APPROVED"                     # card metrics reproduced, physics checks, validity range
test = pp.datasets.load("airfoil_rans_cst_re4e6", split="test")
print(test.n_rows, test.columns[:4])
```

### Before any physics: is this machine ready, and what should I run

```python
import pinneapple as pp

report = pp.doctor("start", verbose=False)          # start | cfd | research | enterprise | all
assert report.ok, [c.name for c in report.failures]  # each failure carries the command that fixes it

rec = pp.recommend("heat conduction in a heat sink cooled by a fan")
print(rec.preset, rec.method, rec.confidence, rec.matched)   # a preset, a method that runs, the terms matched
print(pp.card(rec.preset))                           # what it takes, what it gives back, the program to run
```

### Solve and compare

```python
import numpy as np
import pinneapple as pp
from pinneapple_physics.pde_environment.builder import ProblemBuilder

# laplace(u) = f on the unit square, u = 0 on the boundary, exact u = sin(pi x) sin(pi y)
spec = (ProblemBuilder("poisson").domain(x=(0, 1), y=(0, 1)).fields("u").pde("poisson")
        .bc("dirichlet", field="u", value=0.0, on="x_boundary")
        .bc("dirichlet", field="u", value=0.0, on="y_boundary").build())
problem = pp.PhysicalProblem.from_pde_spec(spec)
ctx = {"source_fn": lambda X, ctx=None: -2 * np.pi**2 * np.sin(np.pi * X[:, 0]) * np.sin(np.pi * X[:, 1])}
exact = lambda X: (np.sin(np.pi * X[:, 0]) * np.sin(np.pi * X[:, 1]))[:, None]

fem = pp.solve(problem, "fem", ctx=ctx, n=24)
pinn = pp.solve(problem, "pinn", ctx=ctx, epochs=200, hidden_dim=16, n_layers=2, n_collocation=256)
table = pp.compare(problem, [fem, pinn], reference="exact", options={"exact": {"fn": exact}})
print(table)                                   # relative L2, RMSE, max error, train and inference cost
assert table.best() == "fem"
```

### Validate any result (never report a field without this)

```python
import numpy as np
import pinneapple as pp

x = y = np.linspace(0, 1, 41)
X, Y = np.meshgrid(x, y, indexing="ij")
T = np.sin(np.pi * X) * np.sinh(np.pi * Y) / np.sinh(np.pi)          # any field on a grid, from any code

card = pp.trust_card({"x": x, "y": y}, T, pde="laplace",
                     dirichlet={"x_min": 0.0, "x_max": 0.0, "y_min": 0.0,
                                "y_max": lambda P: np.sin(np.pi * P[:, 0])},
                     train_bounds={"x": (0, 1), "y": (0, 1)})
print(card)                                    # one line per check, PASS / FAIL / N/A
assert card.decision == "APPROVED"

bad = pp.trust_card({"x": x, "y": y}, 1.2 * T, pde="laplace", dirichlet={"y_max": lambda P: np.sin(np.pi * P[:, 0])})
assert bad.decision == "REJECT"                # harmonic, but the boundary condition is wrong
```

The checks a result needs, and where they come from:

| Check | How |
|---|---|
| PDE residual | `pp.trust_card(..., pde="laplace" / "poisson" / "heat", source=...)` on a grid; for a model, `pinneapple_analysis.validation.PhysicsValidator` |
| Boundary conditions | `dirichlet={face: value or callable}`; `PhysicsValidator.add_boundary_check` |
| Conservation | automatic in `trust_card` for steady problems (net boundary flux = integral of the source); `PhysicsValidator.add_conservation_check` |
| Reference comparison | `reference=` array or callable; `pp.compare(..., reference=...)` |
| Applicability (OOD) | `train_bounds=` (and `query_points=`); `pinneapple_analysis.trust.TrustGate` for model inputs |

### Equal-budget comparison

```python
import numpy as np
import pinneapple as pp

problem = pp.PhysicalProblem.from_preset("burgers_1d", nu=0.01 / np.pi)
budget = {"epochs": 100, "n_collocation": 256, "hidden_dim": 16, "n_layers": 2}
runs = [pp.solve(problem, "pinn", architecture=arch, seed=s, **budget)
        for arch in ("modified_mlp", "siren") for s in (0, 1)]
cmp = pp.compare(problem, runs, reference="analytic")
print(cmp)                                     # same points, same reference, same budget for every run
```

### Why each element of a design exists

```python
from pinneapple_reason import cases, reason

chain = reason(*cases.roof())                  # flat tiles -> pitch -> ventilated ceiling -> radiant barrier
print(chain.explain("en"))                     # every step: the failure, its mechanism and numbers, the fix, why
assert chain.resolved and chain.path()[0][1:] == ("lap_water_ingress", "increase_slope")
```

### A ready-made industrial case

```python
import pinneapple as pp

p = pp.presets.load("water_hammer_valve_closure")      # pp.presets.names() lists them; p.card() is the data sheet
r = p.run(t_close=10.0)                                # SI inputs; the defaults carry their sources
print(r)                                               # outputs, decision (pressure vs PN16), trust report
assert r.trust.decisao == "APPROVED" and p.validate()["all_pass"]   # Joukowsky, rigid-column theory, convergence
fast = p.run(t_close=2.0)                              # too fast: over PN16 and the line cavitates
assert fast.decision["verdict"] == "NOT OK" and fast.trust.decisao != "APPROVED"
```

### Science by area

```python
import pinneapple as pp

atlas = pp.science.atlas()                             # 20 areas; each subarea available / partial / planned
assert pp.science.validate() == []                     # every pointer names code that exists
print([e["name"] for e in pp.science.experiments(dim="3D+t")])
r = pp.science.run("em.hall_effect")                   # 2-D Hall bar vs the Drude coefficient 1/(n q)
print(r)                                               # computed vs reference with its source, checks, trust
assert r.passed and r.trust.decisao == "APPROVED"
```

### Dashboard of a time-dependent result

```python
import numpy as np
import pinneapple as pp
from pinneapple_tools.visualization.dashboard import Chart, Dashboard, Series, Tile

t = np.linspace(0, 2, 12)
theta = 0.5 * np.cos(3 * t)
frames = [np.full((90, 160, 3), int(100 + 100 * (v + 0.5)), dtype=np.uint8) for v in theta]
db = Dashboard("Pendulum", t, frames, charts=[Chart("Angle", "angle [rad]", "time [s]", [Series("theta", theta)])],
               tiles=[Tile("Max angle", float(np.abs(theta).max()), "rad")])
db.to_png("pendulum.png", k=5)
```

### Validation status of a method

```python
from pinneapple_catalog import methods

status = methods.method_status()
validated = [m.id for m in methods.validated_methods("solver")]
print(len(validated), "validated solvers, e.g.", validated[:5])
assert status["S2"]["status"] == "validated"   # linear finite elements: compared with a reference in a test
```

## Project layout

| Path | Contents |
|---|---|
| `pinneapple/` | the `pp` namespace: re-exports and lazy shortcuts (`pp.solve`, `pp.trust_card`, `pp.dashboard`, ...) |
| `pinneapple_physics/` | problems and presets, the PDE compiler, `solve`/`compare`, metrics, physics audit |
| `pinneapple_neural/` | architectures (model registry), trainers, predictors |
| `pinneapple_simulation/` | numerical solvers, external solvers (OpenFOAM, CalculiX), terramechanics, multibody, vehicles |
| `pinneapple_analysis/` | validation, trust (`TrustReport`, `trust_card`), uncertainty, inverse problems |
| `pinneapple_design/` | geometry, CAD, aero (CST airfoils), design optimisation |
| `pinneapple_tools/` | visualisation (studio, dashboard), export, benchmark suite |
| `pinneapple_catalog/` | method catalog and validation status |
| `pinneapple_lab/` | experiment runner, database, trust card per run |
| `pinneapple_mcp/` | the MCP server for agents |
| `pinneapple_flow/` | engineering flows: schema, node catalog, planner, runtime, store (Flow Studio's library) |
| `pinneapple_reason/` | chain of whys: requirements, failure-mode library by physical domain, reasoning engine, reports |
| `pinneapple_science/` | science by area: the atlas, the experiment abstraction and the experiments from 0-D to 3-D + time |
| `pinneapple_futures/` | speculative physics: what-if engine, epistemic schema, plausibility framework and the Lab's demonstrators (built on `pinneapple_science`) |
| `tests/`, `examples/`, `notebooks/colab/`, `docs/` | tests, runnable scripts, Colab notebooks, documentation (mkdocs) |

The table above is the shortlist a reader needs in the first five minutes, not the
inventory: all forty-eight packages, grouped in nine folders by what they do, are on the
[module map](docs/architecture/module_map.md). That map is the canonical one — the
README prints the same tree and `tests/test_module_map.py` fails if the two disagree, so
add a package there, not in a second list.

## Apps from PINNeAPPle-apps and PINNeAPPle-arena

| App | Folder | What it does | Library APIs it uses |
|---|---|---|---|
| Verification Gap | `apps/verification_gap` | A brake rotor that passes at nominal dimensions, Monte Carlo under its machining tolerances: p95, corner stack-up, six checks, TrustReport decision | `pinneapple_analysis.uncertainty.margin.margin_study`, `pinneapple_design.surrogate_inverse.brake_rotor` |
| Design Optimization | `apps/design_optimization` | A NACA section redesigned live for less profile drag at the same lift (MLP surrogate + Adam steps on the design, every iterate re-checked on the physics) | `pinneapple_design.design_optimizer.airfoil_drag.run_design_optimization`, `pinneapple_physics.closed_form.thin_airfoil` |
| Axial-Flux Motor Designer | `apps/afpm_designer` | An axial-flux PM machine (single-sided or double rotor): quasi-3D estimate of cogging, tooth flux linkage and back-EMF constant, then "Verify in 3-D" on the same edge-element grid with the estimate / 3-D ratios and a 3-D view of the field | `pinneapple_simulation.electromagnetics.machines3d.afpm_design` (`estimate`, `verify_3d`, `grid_for`, `field_view_of`), `machines3d.afpm` |
| Model Benchmarking | `apps/model_benchmarking` | Vanilla PINN, SIREN, PIELM and XTFC trained live on viscous Burgers, ranked by accuracy with Arena's physics-aware residual flag | `pinneapple_arena.showcase.run_benchmark` |
| Parameter Discovery | `apps/parameter_discovery` | A PINN recovers the diffusivity of the 1-D heat equation from noisy readings, with the Cramer-Rao bound of those readings | `pinneapple_analysis.inverse_problems.heat_diffusivity.run_inverse_discovery` |
| Predictive Twin | `apps/predictive_twin` | Baseflow-recession twin of a live USGS river gauge: calibrate, forecast, flag a sustained 3-sigma departure | `pinneapple_systems.digital_twin.recession.run_twin`, `pinneapple_systems.digital_twin.io.usgs.fetch_iv` |
| Surrogate Speed | `apps/surrogate_speed` | A heat-sink surrogate timed against a finite-volume fin-cell solve, with their agreement, over seven designs | `pinneapple_design.thermal.fin_array_speed`, `pinneapple_design.surrogate_inverse.heatsink_fins`, `pinneapple_design.thermal.fin_cell.solve_fin_cell` |
| PINNeAPPle Arena | `apps/pinn_arena` | trains registry architectures head to head on 34 problems (reference data, PDE residual, held-out scores), a leaderboard of this server's runs, and a catalog of 95 third-party physics-ML libraries run through their own packages | `pinneapple_arena.pointwise` (`DatasetGenerator`, `PhysicsLossGenerator`, `instantiate_model`, `train_torch_model`, `field_metrics`, `aggregate_leaderboard`), `pinneapple_arena.external` (`MODELS`, `call_infer`, `run_finetune`, `probe_dataset`) |
| HeatSink Design AI | `apps/heatsink_inverse_ai` | fin count / height / thickness of a straight-fin heat sink by descent through a frozen MLP surrogate, re-checked against the fin formula; finite-volume fin-cell cross-check | `pinneapple_design.surrogate_inverse.heatsink_fins`, `pinneapple_design.thermal.fin_cell`, `pinneapple_physics.closed_form.fin_array_conduction` |
| BrakeCool AI | `apps/brakecool_ai` | vented brake-rotor vanes under a sustained load, same loop; Monte Carlo of machining tolerances | `pinneapple_design.surrogate_inverse.brake_rotor`, `pinneapple_analysis.uncertainty.tolerance.propagate` |
| PatchDose AI | `apps/patchdose_ai` | smallest membrane-controlled release patch for a target rate and wear time (generic coefficients, not a medical tool); release over time | `pinneapple_design.surrogate_inverse.transdermal_patch`, `pinneapple_physics.closed_form.membrane_diffusion` |
| RideTune AI | `apps/ridetune_ai` | lighter cantilever-arm section for a fatigue life (Basquin); local elasticities | `pinneapple_design.surrogate_inverse.suspension_arm`, `pinneapple_analysis.sensitivity.local_derivatives` |
| SoundShape AI | `apps/soundshape_ai` | bass-reflex port for a tuning frequency; port-volume vs accuracy sweep | `pinneapple_design.surrogate_inverse.reflex_port`, `pinneapple_physics.closed_form.helmholtz_resonator` |
| Optics Lab | `apps/optics_lab` | aerial image of a lithographic clip through focus: printed CD, NILS, resolution limit λ/(NA(1+σ)), process window, 3-D field view with the checks beside every number | `pinneapple_physics.lithography` (`imaging.aerial_image`, `imaging.socs_kernels`, `metrics.cd_along`, `metrics.nils`, `metrics.process_window`, `imaging.resolution_limit`) |
| Text2Part | `apps/text2part` | plain-language part to a checked CSG / CadQuery recipe, built and measured (local LLM) | `pinneapple_llm.draft_part`, `measure_part`, `export_recipe` |
| MeshBridge | `apps/meshbridge` | CGNS / Exodus / a commercial CFD solver / Abaqus / STL / STEP to an NPZ point bundle or a repaired surface | `pinneapple_simulation.external_solvers.cfd_formats.convert` |
| PhysicsCopilot | `apps/physics_copilot` | plain-language problem to a trained PINN and its guardrail report (local LLM) | `pinneapple_analysis.verification.pipeline.analyze` |
| VerifiedPhysics | `apps/verified_physics` | the same pipeline with candidates, UQ, interventions, inverse problems, knowledge graph, geometry and mesh checks | `pinneapple_analysis.verification` (`pipeline`, `uncertainty_inverse`, `causal_discrepancy`, `knowledge_graph`, ...) |
| SatScreen | `apps/satscreen` | closest approach and 2-D Gaussian Pc in Clohessy-Wiltshire motion, J2 propagation | `pinneapple_physics.astro.conjunction`, `presets.astrophysics.cw_exact_velocity`, `pinneapple_llm.draft_preset_kwargs` |
| FlowTrace | `apps/flowtrace` | cross-correlation PIV from a video or image frames | `pinneapple_perception.video_piv`, `pinneapple_perception.piv_tools` |
| NozzleScreen | `apps/nozzle_screen` | ideal rocket nozzle and a PINN cross-check with their disagreement | `pinneapple_physics.closed_form.rocket_nozzle`, `pinneapple_analysis.verification.nozzle_crosscheck` |
| RoverMobility | `apps/rover_mobility` | Bekker-Wong surrogate drawbar pull against slip, constraints R1-R4 checked one by one | `pinneapple_simulation.terramechanics.mobility` |
| GovernedCard | `apps/governed_card` | model cards issued only from a guardrail run against the model | `pinneapple_hub.verified_card.certify_model` |
| HelioTFC | `apps/helio_tfc` | solar-cycle envelope: EMD, Hilbert amplitude, end-point-constrained ELM fit (live SILSO data) | `pinneapple_systems.time_series.solar_cycle` |
| OrbitWatch | `apps/orbitwatch` | band reflectance / NDVI change between dated images, HTML report (Sentinel-2 via Earth Engine) | `pinneapple_perception.change_detection`, `pinneapple_perception.sentinel2` |

## Tests and lint

```bash
pytest tests/test_public_api.py tests/test_manufactured_solutions.py -q    # the must-pass core
pytest tests/test_agents_md.py tests/test_mcp_server.py -q                  # this file and the MCP server
python scripts/run_colab_notebooks.py --smoke                               # every Colab notebook, tiny sizes
pinneapple check <result dirs or models>                                    # physics linter (pinneapple_check)
python scripts/check_app_helpers.py                                         # apps/examples only compose library calls
python scripts/check_experiment_manifests.py                                # every examples/* folder has a valid experiment.json
ruff check <changed files>
```

CI (`.github/workflows/tests.yml`): public API, distribution contents, manufactured-solution physics tests, the first
example from a clean wheel, and the Colab notebooks in smoke mode. A user-visible change goes in a new file
`changelog.d/<slug>.<category>.md` (see `changelog.d/README.md`), never in `CHANGELOG.md` itself, so parallel pull
requests do not conflict.

## Generated files

These are built where they are used and git-ignored; never commit them (a committed copy makes every other open pull
request conflict on the next merge):

| File | Built by | Where |
|---|---|---|
| `data/web/hub/index.json` | `python -m pinneapple_hub.library build` | on first `hub.load_index()` (a cache), at `docker build` of `apps/hub` |
| `docs/flow_studio/COVERAGE.md` | `python -m pinneapple_flow coverage -o docs/flow_studio/COVERAGE.md` | the docs build (`tools/gen_flow_docs.py`) |
| `docs/flow_studio/EXAMPLES_AS_FLOWS.md` | `python -m pinneapple_flow example-flows doc` | the docs build (`tools/gen_flow_docs.py`) |
| `docs/studio/COVERAGE.md` | `python -m pinneapple_studio coverage -o docs/studio/COVERAGE.md` | the docs build (`tools/gen_flow_docs.py`); the `generated` job also fails on a coverage problem |
| `docs/pt/_mapa/inventario.json` | `python docs/pt/_mapa/inventario.py` | before `gerar.py` / `checar_prosa.py` (the map of the library in Portuguese) |

Run the command to see one locally (and `build` again after changing a Hub source: the cached index is not refreshed
on its own). What is committed are the measurements they are built from: the Hub's recorded snippet runs, one file per
item in `data/web/hub/snippet_runs/` (`python -m pinneapple_hub.library run --stale` records new or changed snippets),
and the flow runs in `src/pinneapple_flow/flows/examples/measured.json`. The `generated` job of
`.github/workflows/tests.yml` builds all three from a fresh clone and fails when a snippet has no passing run of its
current code, a module has neither a flow node nor a reason, an example folder has neither a flow nor a reason, or the
docs site does not build.

That whole job runs locally with `make generated` (`python scripts/check_generated.py`). It needs the docs toolchain
for its last step, so install it once (`pip install -r requirements-docs.txt`); without it the script says so and
`--skip-docs` runs the other five steps. The commands are read from the workflow by
`tests/test_generated_job_gate.py`, so the local run cannot cover less than CI without a test failing.

## Never do

- Do not put reusable logic (physics, numerics, geometry, data processing, metrics, plotting helpers, trust checks,
  IO, solvers, training loops) in `apps/`, `examples/`, `scripts/` or notebooks: it goes in a `pinneapple*` package
  with a public API and tests, and the app or example imports it. Apps keep only glue (routes, schemas, UI, deploy).
  `python scripts/check_app_helpers.py` flags new local helper modules and copies of library helpers; the inventory is
  [docs/dev/LIBRARY_CONSOLIDATION.md](docs/dev/LIBRARY_CONSOLIDATION.md).
- Do not write a raw PyTorch training loop when `pp.solve`, a trainer or a registered model already does the job.
- Do not report a result (a number, a field, a plot, "it works") without its physics checks: a trust card or the
  equivalent residual, boundary-condition, conservation and reference checks, and say which ones failed.
- Do not call a method validated unless `pinneapple_catalog` says so; "tested" is not "validated".
- Do not copy GPL (or other copyleft) code into this Apache-2.0 repository; reimplement from the paper and cite it.
- Do not invent reference values or citations; every reference number needs its source.
- Do not widen tolerances or skip a failing check to get a pass; fix the cause or report the failure.
- Do not commit a generated file (see "Generated files"); commit what it is built from and run its command locally.
- Do not add an `examples/*` folder without a valid `experiment.json`: wrap the script in
  `pinneapple_lab.experiment(...)` (or start from `python -m pinneapple_lab scaffold <name>`, or run
  `python -m pinneapple_lab register <folder>`). CI fails otherwise (`scripts/check_experiment_manifests.py`), and a
  metric in a manifest needs its measured value, unit and how it was measured.
