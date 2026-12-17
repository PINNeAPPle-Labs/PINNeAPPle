# PINNeAPPle Agent Skills catalog

120 skills in 13 categories. Each is a distinct workflow with a groundable API or worked recipe. Skills are instructions, not a certificate of runtime availability or physical validity. Inspect the referenced source and verify installed capabilities before execution. For installation see [README](README.md). The [JSON catalog](catalog.json) records the source ref and reference paths.

## Foundational routing (7)

- [pinneapple-discover](pinneapple-discover/SKILL.md) — Discover supported Physics AI workflows in PINNeAPPle and choose a solver, pretrained model, architecture, dataset, or reference example. Use for new engineering problems, CFD surrogate selection, model/data shape routing, or questions about what the installed library supports.
- [pinneapple-data](pinneapple-data/SKILL.md) — Audit, ingest, pair and split simulation, CAE, CFD, sensor, mesh or field data for PINNeAPPle training. Use for CSV, NPZ, VTK, OpenFOAM, HDF5, dataset manifests, unit/mesh alignment, data readiness and leakage prevention.
- [pinneapple-surrogate](pinneapple-surrogate/SKILL.md) — Train, benchmark, export and query PINNeAPPle surrogate models for CFD, structural, thermal and other simulation data. Use for parametric regression, neural operators (FNO, DeepONet), mesh/point models (MeshGraphNet, Transolver), simulation-to-model pipelines, and verified predictions.
- [pinneapple-pinn](pinneapple-pinn/SKILL.md) — Formulate and solve PDEs with physics-informed neural networks in PINNeAPPle. Use for custom PDEs, initial and boundary conditions, collocation, physics-only training, inverse coefficients, PINN failure diagnostics, and comparison with exact or classical solvers.
- [pinneapple-cfd](pinneapple-cfd/SKILL.md) — Plan and run checked CFD/CAE solver workflows and simulation campaigns for PINNeAPPle surrogate training. Use for OpenFOAM, CAD-to-mesh and parameter sweeps, CFD reference data, aerodynamic fields, heat transfer, native or external solver availability, and FEM structural references.
- [pinneapple-veriphysics](pinneapple-veriphysics/SKILL.md) — Verify and validate physics simulations, PINNs, surrogate models, external predictions and digital twins with VeriPhysics, trust cards, uncertainty quantification, applicability/OOD and evidence dossiers. Use before interpreting predictions, deployment, optimization, engineering decisions or client deliverables.
- [pinneapple-digital-twin](pinneapple-digital-twin/SKILL.md) — Build and test an evidence-aware PINNeAPPle digital twin with state, sensor streams, surrogate or process models, observation updates, drift/anomaly monitoring, replay, and deployment boundaries. Use for dynamic engineering assets, live telemetry, state estimation and operational monitoring.

## Platform, deployment and operations (12)

- [pinneapple-program-audit](pinneapple-program-audit/SKILL.md) — Audit PINNeAPPle implementation status, phase acceptance evidence, and blockers before roadmap or release decisions.
- [pinneapple-evidence-bound-report](pinneapple-evidence-bound-report/SKILL.md) — Generate engineering reports whose claims are constrained by measured evidence and available writers.
- [pinneapple-model-card-inference](pinneapple-model-card-inference/SKILL.md) — Load versioned model registry artifacts and inspect digest, model cards, schema and query applicability.
- [pinneapple-studio-flow-editing](pinneapple-studio-flow-editing/SKILL.md) — Compose and validate typed PINNeAPPle Flow Studio graphs programmatically without duplicating scientific code.
- [pinneapple-workflow-orchestration](pinneapple-workflow-orchestration/SKILL.md) — Build restartable typed execution DAGs with caching, retry, cancellation and provenance.
- [pinneapple-distributed-compute](pinneapple-distributed-compute/SKILL.md) — Probe local or remote compute targets and array backends before distributing Physics AI work.
- [pinneapple-continual-learning](pinneapple-continual-learning/SKILL.md) — Assess catastrophic forgetting, drift and version replacement using independent evidence.
- [pinneapple-guarded-serving](pinneapple-guarded-serving/SKILL.md) — Export validated models and design a serving boundary that checks schema, units, applicability and fallback.
- [pinneapple-engineering-asset-registry](pinneapple-engineering-asset-registry/SKILL.md) — Save and retrieve versioned engineering artifacts with content hashes and traceable dependency graph.
- [pinneapple-embedded-onnx-inference](pinneapple-embedded-onnx-inference/SKILL.md) — Export a physics-aware ONNX inference graph and measure its runtime and residual flags on a target device.
- [pinneapple-industrial-closed-loop](pinneapple-industrial-closed-loop/SKILL.md) — Compose a verified industrial optimization/surrogate workflow from catalog and trusted reference solver.
- [pinneapple-ddp-pinn-training](pinneapple-ddp-pinn-training/SKILL.md) — Configure distributed data-parallel PINN training while preserving comparable physics checks.

## Problem definition, geometry and meshing (9)

- [pinneapple-domain-frames](pinneapple-domain-frames/SKILL.md) — Construct domains, coordinate frames and tagged interfaces for multiphysics problems before meshing or sampling.
- [pinneapple-cad-drawing-check](pinneapple-cad-drawing-check/SKILL.md) — Read, generate and independently check CAD geometry, DXF drawings and STEP solids.
- [pinneapple-mesh-quality](pinneapple-mesh-quality/SKILL.md) — Generate, import, convert and inspect structured or unstructured meshes with quality and mesh operator checks.
- [pinneapple-problem-specification](pinneapple-problem-specification/SKILL.md) — Create well-posed and dimensionally consistent physical problem specifications and verify PDE/BC/IC consistency.
- [pinneapple-materials-equations](pinneapple-materials-equations/SKILL.md) — Retrieve sourced material properties and compile dimensionally consistent equations for a study.
- [pinneapple-generative-cad](pinneapple-generative-cad/SKILL.md) — Turn mechanical requirements into a validated geometry intermediate representation and measured CAD solid.
- [pinneapple-parametric-geometry-constraints](pinneapple-parametric-geometry-constraints/SKILL.md) — Generate physically admissible geometry variants using declared parametric constraints and reproducible hashes.
- [pinneapple-geometry-library](pinneapple-geometry-library/SKILL.md) — Discover and regenerate documented geometry-library parts and choose appropriate detail level.
- [pinneapple-surface-morphing](pinneapple-surface-morphing/SKILL.md) — Deform arbitrary surface meshes into a parameterized design space while rejecting invalid bodies.

## Simulation and numerical methods (13)

- [pinneapple-solver-result-contract](pinneapple-solver-result-contract/SKILL.md) — Consume and compare PINNeAPPle Solution objects, result contracts, execution budgets and cancellation.
- [pinneapple-native-solver-bridges](pinneapple-native-solver-bridges/SKILL.md) — Prepare, run and read native OpenFOAM, FEniCSx, CalculiX, SU2 or other registered external solver backends through the SolverCase contract.
- [pinneapple-numerical-linear-algebra](pinneapple-numerical-linear-algebra/SKILL.md) — Select and assess linear algebra, iterative solvers, spectral/modal reduction and classical numerical method families.
- [pinneapple-automatic-solver-selection](pinneapple-automatic-solver-selection/SKILL.md) — Use the PINNeAPPle solver selector to produce a reasoned solver choice or refuse an unsupported case.
- [pinneapple-conservative-coupling](pinneapple-conservative-coupling/SKILL.md) — Transfer fields between nonmatching discretizations and test coupled multiphysics convergence.
- [pinneapple-ahmed-body-surrogate](pinneapple-ahmed-body-surrogate/SKILL.md) — Run an Ahmed-body external-flow surrogate study from slant-angle geometry to checked CFD, drag and pressure predictions.
- [pinneapple-fmu-modelica](pinneapple-fmu-modelica/SKILL.md) — Import or test FMI/FMUs in a compatible runtime for simulation and training data generation.
- [pinneapple-immersed-geometry-analysis](pinneapple-immersed-geometry-analysis/SKILL.md) — Solve heat or elasticity on SDF/voxel/STL geometry with immersed finite-cell methods.
- [pinneapple-jaxfluids-bridge](pinneapple-jaxfluids-bridge/SKILL.md) — Probe JAX-Fluids integration for differentiable compressible cases and verify gradients.
- [pinneapple-les-subgrid-closures](pinneapple-les-subgrid-closures/SKILL.md) — Compare documented Smagorinsky, dynamic Smagorinsky and WALE subgrid closure residual formulations.
- [pinneapple-mujoco-robot-rollouts](pinneapple-mujoco-robot-rollouts/SKILL.md) — Generate checked offline MuJoCo robot/physical-system trajectories for Physical AI data.
- [pinneapple-openfoam-numerical-preflight](pinneapple-openfoam-numerical-preflight/SKILL.md) — Inspect known OpenFOAM connector numerical limits before running a campaign.
- [pinneapple-material-point-method](pinneapple-material-point-method/SKILL.md) — Simulate offline particle/continuum dynamics with MPM material models and checked coupling.

## Data and simulation campaigns (6)

- [pinneapple-parametric-simulation-factory](pinneapple-parametric-simulation-factory/SKILL.md) — Build a reproducible reference simulation campaign with design of experiments, geometry, solver, dataset and QC.
- [pinneapple-split-generalization-audit](pinneapple-split-generalization-audit/SKILL.md) — Audit group, temporal, parameter-band and fidelity splits for leakage and out-of-domain evidence.
- [pinneapple-active-learning](pinneapple-active-learning/SKILL.md) — Choose next expensive simulations using adaptive acquisitions, stop rules and multi-fidelity evidence.
- [pinneapple-astronomy-fits](pinneapple-astronomy-fits/SKILL.md) — Import/export FITS astronomy fields with sky coordinates, units, time and provenance.
- [pinneapple-doe-campaign-planning](pinneapple-doe-campaign-planning/SKILL.md) — Plan simulations to cover an admissible parameter space while avoiding duplicate completed runs.
- [pinneapple-lpm-case-pipeline](pinneapple-lpm-case-pipeline/SKILL.md) — Build geometry/mesh/DOE/solver case pipelines for native Large Physics Model campaigns.

## Models, operators and training (28)

- [pinneapple-direct-surrogate-api](pinneapple-direct-surrogate-api/SKILL.md) — Construct, train and persist a supported model directly through pp.surrogate using its representation contract.
- [pinneapple-architecture-capabilities](pinneapple-architecture-capabilities/SKILL.md) — Screen model architectures by input kinds, dimensions, topology, physics loss and measured cost.
- [pinneapple-field-benchmark](pinneapple-field-benchmark/SKILL.md) — Benchmark field architectures on the same independent data, seeds, scoring support and compute budget.
- [pinneapple-autosurrogate-hpo](pinneapple-autosurrogate-hpo/SKILL.md) — Screen model candidates and run bounded hyperparameter search with AutoSurrogate.
- [pinneapple-physics-loss-diagnostics](pinneapple-physics-loss-diagnostics/SKILL.md) — Diagnose PINN and hybrid physics loss term imbalance, gradients and weighting strategies.
- [pinneapple-tabular-estimators](pinneapple-tabular-estimators/SKILL.md) — Train classical tabular engineering regressors and feature pipelines for scalar quantities of interest.
- [pinneapple-zoo-finetuning](pinneapple-zoo-finetuning/SKILL.md) — Evaluate fine-tuning a published zoo model against unchanged and from-scratch baselines.
- [pinneapple-geometry-conditioned-surrogate](pinneapple-geometry-conditioned-surrogate/SKILL.md) — Assess field surrogate generalization to unseen shapes and out-of-range geometry parameters.
- [pinneapple-geometry-token-operator](pinneapple-geometry-token-operator/SKILL.md) — Build and compare raw point-cloud geometry token operators for spatial field queries.
- [pinneapple-hybrid-deeponet](pinneapple-hybrid-deeponet/SKILL.md) — Compare hybrid DeepONet branch/trunk architecture options and real-data transfer calibration.
- [pinneapple-integral-equation-solver](pinneapple-integral-equation-solver/SKILL.md) — Solve Fredholm or Volterra equations with supported PINNeAPPle compiler and independent quadrature references.
- [pinneapple-rom-meshless-study](pinneapple-rom-meshless-study/SKILL.md) — Compare reduced-order models and meshless solvers on held-out snapshots or known PDE references.
- [pinneapple-fno-grid-fields](pinneapple-fno-grid-fields/SKILL.md) — Train and verify Fourier neural operators on regular-grid PDE field mappings, including Burgers and Darcy data.
- [pinneapple-meshgraphnet-fields](pinneapple-meshgraphnet-fields/SKILL.md) — Train MeshGraphNet graph surrogates on mesh-based CFD or elasticity field data.
- [pinneapple-transolver-point-fields](pinneapple-transolver-point-fields/SKILL.md) — Train point-feature and geometry-aware Transolver field models with verified spatial and geometry inputs.
- [pinneapple-deeponet-time-stepper](pinneapple-deeponet-time-stepper/SKILL.md) — Compare DeepONet and FNO step operators on reaction-diffusion trajectories.
- [pinneapple-pod-dmd-wake](pinneapple-pod-dmd-wake/SKILL.md) — Fit POD/DMD reduced flow models on cylinder wake snapshots and check modal stability.
- [pinneapple-operator-inference](pinneapple-operator-inference/SKILL.md) — Fit a reduced operator-inference time stepper and verify conservation and fine-scale fidelity.
- [pinneapple-gaussian-process-thermal](pinneapple-gaussian-process-thermal/SKILL.md) — Build and verify a GP surrogate for thermal convection or heat-sink scalar temperature rise.
- [pinneapple-hamiltonian-neural-ode](pinneapple-hamiltonian-neural-ode/SKILL.md) — Compare Hamiltonian and plain Neural ODE dynamics against conserved-energy reference trajectories.
- [pinneapple-physics-diffusion](pinneapple-physics-diffusion/SKILL.md) — Generate physics-aware Darcy field samples and check physical realism, diversity and memorization.
- [pinneapple-modal-regression](pinneapple-modal-regression/SKILL.md) — Train tabular structural natural-frequency models with dimensional and metamorphic physics checks.
- [pinneapple-symbolic-hard-boundaries](pinneapple-symbolic-hard-boundaries/SKILL.md) — Compile symbolic differential residuals and enforce hard versus soft boundary conditions in PINNs.
- [pinneapple-domain-decomposition-pinn](pinneapple-domain-decomposition-pinn/SKILL.md) — Use domain-decomposition PINNs with overlapping subdomains and checked interface continuity.
- [pinneapple-causal-pinn-training](pinneapple-causal-pinn-training/SKILL.md) — Train temporal PINNs with causal time chunks and validate early-to-late propagation.
- [pinneapple-meta-learning-pde](pinneapple-meta-learning-pde/SKILL.md) — Evaluate meta-learning initialization and few-shot adaptation across PDE parameter families.
- [pinneapple-pinn-transfer-learning](pinneapple-pinn-transfer-learning/SKILL.md) — Fine-tune PINNs across different physical parameter regimes and compare from-scratch results.
- [pinneapple-koopman-latent-dynamics](pinneapple-koopman-latent-dynamics/SKILL.md) — Train Koopman autoencoders for nonlinear trajectories and validate latent multi-step dynamics.

## Verification, validation and uncertainty (10)

- [pinneapple-external-model-adapter](pinneapple-external-model-adapter/SKILL.md) — Adapt external callable, Torch, scikit-learn, XGBoost, Keras, JAX or ONNX models for VeriPhysics checks.
- [pinneapple-uncertainty-method-selection](pinneapple-uncertainty-method-selection/SKILL.md) — Select UQ estimators for epistemic, aleatoric, propagation or external-model uncertainty.
- [pinneapple-interval-calibration](pinneapple-interval-calibration/SKILL.md) — Calibrate and compare prediction intervals, propagate an uncertainty budget and assess coverage.
- [pinneapple-experimental-metrology](pinneapple-experimental-metrology/SKILL.md) — Compare real measurements and model results with instrument calibration and uncertainty budgets.
- [pinneapple-dimensional-consistency](pinneapple-dimensional-consistency/SKILL.md) — Check equation terms, declared dimensions and units before physical model training or inference.
- [pinneapple-evidence-ledger](pinneapple-evidence-ledger/SKILL.md) — Seal check results and input identities in an auditable VeriPhysics evidence ledger.
- [pinneapple-physicsnemo-verification](pinneapple-physicsnemo-verification/SKILL.md) — Validate PhysicsNeMo or other external operator-model predictions using PINNeAPPle without retraining the external model.
- [pinneapple-residual-error-bounds](pinneapple-residual-error-bounds/SKILL.md) — Estimate error from a physics residual using supported guaranteed elliptic bounds or calibrated empirical bounds.
- [pinneapple-autoregressive-rollout](pinneapple-autoregressive-rollout/SKILL.md) — Verify long-horizon surrogate rollout stability and define measured trustworthy horizon.
- [pinneapple-training-physics-monitor](pinneapple-training-physics-monitor/SKILL.md) — Attach physics validation callbacks to supported training frameworks and detect deteriorating physical metrics during training.

## Inverse problems and optimization (8)

- [pinneapple-inverse-problem-builder](pinneapple-inverse-problem-builder/SKILL.md) — Build inverse problems from solver results, PINNs, surrogate artifacts or callables and actual measurements.
- [pinneapple-inverse-method-selection](pinneapple-inverse-method-selection/SKILL.md) — Choose an inverse estimator after testing structural and practical identifiability.
- [pinneapple-verified-inverse-design](pinneapple-verified-inverse-design/SKILL.md) — Generate constrained candidate designs with surrogates and verify higher-fidelity feasibility and manufacturability.
- [pinneapple-design-space-exploration](pinneapple-design-space-exploration/SKILL.md) — Explore design space with DOE, global sensitivity, Pareto feasibility and objective constraints.
- [pinneapple-bayesian-optimization](pinneapple-bayesian-optimization/SKILL.md) — Optimize expensive engineering objectives with bounded Bayesian optimization and measured reference-call budget.
- [pinneapple-boundary-observation-operator](pinneapple-boundary-observation-operator/SKILL.md) — Map field models to Dirichlet values and Neumann normal derivatives at measured boundary sensors.
- [pinneapple-engineering-reasoning](pinneapple-engineering-reasoning/SKILL.md) — Trace engineering requirements to computed failure modes, countermeasures and checked design decisions.
- [pinneapple-topology-optimization](pinneapple-topology-optimization/SKILL.md) — Run constrained SIMP density topology optimization with filtering/projection and verified sensitivities.

## Digital twins and control (4)

- [pinneapple-sensor-assimilation](pinneapple-sensor-assimilation/SKILL.md) — Align sensor streams and validate state estimation/filter updates against independent reference trajectories.
- [pinneapple-hierarchical-twins](pinneapple-hierarchical-twins/SKILL.md) — Compose multi-rate digital twin components through typed ports with retained evidence.
- [pinneapple-component-library](pinneapple-component-library/SKILL.md) — Select engineering components and connect validated process elements with typed ports.
- [pinneapple-control-simulation](pinneapple-control-simulation/SKILL.md) — Analyze and tune simulated feedback loops using stability, controllability, margins and reference trajectories.

## Visualization (2)

- [pinneapple-field-visualization](pinneapple-field-visualization/SKILL.md) — Render scalar/vector/tensor fields and trajectories and verify exported data-backed visualization artifacts.
- [pinneapple-blender-threejs](pinneapple-blender-threejs/SKILL.md) — Export physics fields and trajectories to Three.js, Blender, GLB/PLY or supported Unity workflows.

## Scientific research (3)

- [pinneapple-scientific-discovery](pinneapple-scientific-discovery/SKILL.md) — Fit candidate governing equations with SINDy/PDE-FIND and test dimensional consistency and held-out generalization.
- [pinneapple-autonomous-physics-lab](pinneapple-autonomous-physics-lab/SKILL.md) — Plan a scientific loop over a costly reference simulator with a fixed mission, evidence and experiment budget.
- [pinneapple-physics-world-model](pinneapple-physics-world-model/SKILL.md) — Prepare physics-consistent frame datasets and assess world-model or sim-to-real adapter outputs.

## Benchmark protocols (3)

- [pinneapple-airfrans-submission](pinneapple-airfrans-submission/SKILL.md) — Run a reproducible AirfRANS model campaign for official FluidsBench scoring and packaging.
- [pinneapple-vehicle-crash-field-benchmark](pinneapple-vehicle-crash-field-benchmark/SKILL.md) — Benchmark vehicle surface-pressure and structural crash dynamics field surrogates with geometry holdouts.
- [pinneapple-fluidsbench-scoring](pinneapple-fluidsbench-scoring/SKILL.md) — Map native CFD-surrogate outputs to official FluidsBench scoring support and build validated result packages.

## Engineering domain workflows (15)

- [pinneapple-vivaldi-antenna](pinneapple-vivaldi-antenna/SKILL.md) — Evaluate parametric Vivaldi antenna designs with external electromagnetic FEM, surrogate and verified design constraints.
- [pinneapple-calculix-axisymmetric](pinneapple-calculix-axisymmetric/SKILL.md) — Generate and check CalculiX axisymmetric radial/axial meshes and CAX4/CAX8 structural decks.
- [pinneapple-compact-range-reflector](pinneapple-compact-range-reflector/SKILL.md) — Evaluate compact antenna range quiet-zone amplitude/phase performance and reflector/feed tradeoffs.
- [pinneapple-digital-oilfield](pinneapple-digital-oilfield/SKILL.md) — Use the illustrative digital oil field workflow for production trajectories and ESP anomaly checks.
- [pinneapple-maxwell-field-verification](pinneapple-maxwell-field-verification/SKILL.md) — Select electromagnetic solver references and assess E/H fields against Maxwell equations.
- [pinneapple-enso-forecasting](pinneapple-enso-forecasting/SKILL.md) — Compare physical, neural and hybrid ENSO/SST forecasts on fixed lead-time and temporal holdouts.
- [pinneapple-flight-dynamics](pinneapple-flight-dynamics/SKILL.md) — Simulate civilian aircraft flight dynamics, trim, gust response and compare reference stability derivatives.
- [pinneapple-hull-resistance](pinneapple-hull-resistance/SKILL.md) — Plan verified hull resistance and field surrogate studies over ship geometries.
- [pinneapple-electric-motor-multiphysics](pinneapple-electric-motor-multiphysics/SKILL.md) — Explore 3D electric motor thermal/electromagnetic surrogate design optimization and verify selected front.
- [pinneapple-multirotor-fault-detection](pinneapple-multirotor-fault-detection/SKILL.md) — Simulate civilian multirotor dynamics and evaluate sensor/physical fault detection offline.
- [pinneapple-modal-nvh](pinneapple-modal-nvh/SKILL.md) — Analyze structural vibration modes and harmonic response, damping and validated modal surrogate sweeps.
- [pinneapple-structural-dynamics](pinneapple-structural-dynamics/SKILL.md) — Verify transient mass-spring-damper or modal response from numerical, learned and measured references.
- [pinneapple-periodic-em-unit-cell](pinneapple-periodic-em-unit-cell/SKILL.md) — Benchmark periodic EM unit-cell frequency/scan surrogate and equal-reference-budget optimization.
- [pinneapple-usd-structural-surrogate](pinneapple-usd-structural-surrogate/SKILL.md) — Probe OpenUSD assets and use checked structural simulation plus grid-FNO for variant fields.
- [pinneapple-wind-farm-scada](pinneapple-wind-farm-scada/SKILL.md) — Assess wind-power curves and analytical wake models against chronological public or provided SCADA data.

