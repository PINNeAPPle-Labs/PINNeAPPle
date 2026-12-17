# PINNeAPPle Agent Skills catalog

250 skills in 13 categories. Each is a distinct workflow with a groundable API or worked recipe. Skills are instructions, not a certificate of runtime availability or physical validity. Inspect the referenced source and verify installed capabilities before execution. For installation see [README](README.md). The [JSON catalog](catalog.json) records the source ref and reference paths.

## Foundational routing (7)

- [pinneapple-discover](pinneapple-discover/SKILL.md) — Discover supported Physics AI workflows in PINNeAPPle and choose a solver, pretrained model, architecture, dataset, or reference example. Use for new engineering problems, CFD surrogate selection, model/data shape routing, or questions about what the installed library supports.
- [pinneapple-data](pinneapple-data/SKILL.md) — Audit, ingest, pair and split simulation, CAE, CFD, sensor, mesh or field data for PINNeAPPle training. Use for CSV, NPZ, VTK, OpenFOAM, HDF5, dataset manifests, unit/mesh alignment, data readiness and leakage prevention.
- [pinneapple-surrogate](pinneapple-surrogate/SKILL.md) — Train, benchmark, export and query PINNeAPPle surrogate models for CFD, structural, thermal and other simulation data. Use for parametric regression, neural operators (FNO, DeepONet), mesh/point models (MeshGraphNet, Transolver), simulation-to-model pipelines, and verified predictions.
- [pinneapple-pinn](pinneapple-pinn/SKILL.md) — Formulate and solve PDEs with physics-informed neural networks in PINNeAPPle. Use for custom PDEs, initial and boundary conditions, collocation, physics-only training, inverse coefficients, PINN failure diagnostics, and comparison with exact or classical solvers.
- [pinneapple-cfd](pinneapple-cfd/SKILL.md) — Plan and run checked CFD/CAE solver workflows and simulation campaigns for PINNeAPPle surrogate training. Use for OpenFOAM, CAD-to-mesh and parameter sweeps, CFD reference data, aerodynamic fields, heat transfer, native or external solver availability, and FEM structural references.
- [pinneapple-veriphysics](pinneapple-veriphysics/SKILL.md) — Verify and validate physics simulations, PINNs, surrogate models, external predictions and digital twins with VeriPhysics, trust cards, uncertainty quantification, applicability/OOD and evidence dossiers. Use before interpreting predictions, deployment, optimization, engineering decisions or client deliverables.
- [pinneapple-digital-twin](pinneapple-digital-twin/SKILL.md) — Build and test an evidence-aware PINNeAPPle digital twin with state, sensor streams, surrogate or process models, observation updates, drift/anomaly monitoring, replay, and deployment boundaries. Use for dynamic engineering assets, live telemetry, state estimation and operational monitoring.

## Platform, deployment and operations (25)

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
- [pinneapple-agent-workbench](pinneapple-agent-workbench/SKILL.md) — Operate the agent workbench for an engineering task.
- [pinneapple-backend-selection](pinneapple-backend-selection/SKILL.md) — Choose between PyTorch and JAX training backends.
- [pinneapple-engineering-gui-workflow](pinneapple-engineering-gui-workflow/SKILL.md) — Use the engineering GUI agent without bypassing review.
- [pinneapple-example-discovery](pinneapple-example-discovery/SKILL.md) — Find a runnable example relevant to a new problem.
- [pinneapple-flow-schema-validation](pinneapple-flow-schema-validation/SKILL.md) — Validate a computational workflow graph schema.
- [pinneapple-scientific-entrypoint](pinneapple-scientific-entrypoint/SKILL.md) — Route a scientific request through supported entry points.
- [pinneapple-mcp-tool-integration](pinneapple-mcp-tool-integration/SKILL.md) — Connect an engineering agent to documented MCP tools.
- [pinneapple-llm-pipeline-quality](pinneapple-llm-pipeline-quality/SKILL.md) — Assess quality of an LLM-assisted engineering pipeline.
- [pinneapple-pipeline-advisor](pinneapple-pipeline-advisor/SKILL.md) — Select a workflow pipeline using documented advice.
- [pinneapple-pipeline-architecture](pinneapple-pipeline-architecture/SKILL.md) — Plan a modular engineering pipeline DAG without claiming execution.
- [pinneapple-problem-solving-route](pinneapple-problem-solving-route/SKILL.md) — Select a documented problem-solving route.
- [pinneapple-workflow-runner](pinneapple-workflow-runner/SKILL.md) — Run a documented workflow with explicit stage outcomes.
- [pinneapple-lpm-solver-execution](pinneapple-lpm-solver-execution/SKILL.md) — Run authorized external LPM solver commands with logs and timeout.

## Problem definition, geometry and meshing (13)

- [pinneapple-domain-frames](pinneapple-domain-frames/SKILL.md) — Construct domains, coordinate frames and tagged interfaces for multiphysics problems before meshing or sampling.
- [pinneapple-cad-drawing-check](pinneapple-cad-drawing-check/SKILL.md) — Read, generate and independently check CAD geometry, DXF drawings and STEP solids.
- [pinneapple-mesh-quality](pinneapple-mesh-quality/SKILL.md) — Generate, import, convert and inspect structured or unstructured meshes with quality and mesh operator checks.
- [pinneapple-problem-specification](pinneapple-problem-specification/SKILL.md) — Create well-posed and dimensionally consistent physical problem specifications and verify PDE/BC/IC consistency.
- [pinneapple-materials-equations](pinneapple-materials-equations/SKILL.md) — Retrieve sourced material properties and compile dimensionally consistent equations for a study.
- [pinneapple-generative-cad](pinneapple-generative-cad/SKILL.md) — Turn mechanical requirements into a validated geometry intermediate representation and measured CAD solid.
- [pinneapple-parametric-geometry-constraints](pinneapple-parametric-geometry-constraints/SKILL.md) — Generate physically admissible geometry variants using declared parametric constraints and reproducible hashes.
- [pinneapple-geometry-library](pinneapple-geometry-library/SKILL.md) — Discover and regenerate documented geometry-library parts and choose appropriate detail level.
- [pinneapple-surface-morphing](pinneapple-surface-morphing/SKILL.md) — Deform arbitrary surface meshes into a parameterized design space while rejecting invalid bodies.
- [pinneapple-geometry-latent-codes](pinneapple-geometry-latent-codes/SKILL.md) — Construct and audit geometry latent representations.
- [pinneapple-interlocking-components](pinneapple-interlocking-components/SKILL.md) — Analyze parametric interlocking component geometry.
- [pinneapple-mesh-generation](pinneapple-mesh-generation/SKILL.md) — Generate and inspect a simulation mesh.
- [pinneapple-step-brep-intake](pinneapple-step-brep-intake/SKILL.md) — Import and validate STEP boundary representations.

## Simulation and numerical methods (26)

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
- [pinneapple-external-solver-interchange](pinneapple-external-solver-interchange/SKILL.md) — Exchange data with an external solver using explicit contracts.
- [pinneapple-football-flow-analysis](pinneapple-football-flow-analysis/SKILL.md) — Reproduce sports-ball flight and compare physics baselines on public tracking data.
- [pinneapple-hemodynamics-4dflow](pinneapple-hemodynamics-4dflow/SKILL.md) — Analyze 4D flow datasets for research.
- [pinneapple-julia-solver-bridge](pinneapple-julia-solver-bridge/SKILL.md) — Integrate supported Julia computations.
- [pinneapple-maritime-operability](pinneapple-maritime-operability/SKILL.md) — Estimate marine operability for specified conditions.
- [pinneapple-rover-terrain-modeling](pinneapple-rover-terrain-modeling/SKILL.md) — Evaluate a rover terrain interaction model.
- [pinneapple-ramp-campaign](pinneapple-ramp-campaign/SKILL.md) — Execute a simulation ramp campaign under checked conditions.
- [pinneapple-structural-data-ingestion](pinneapple-structural-data-ingestion/SKILL.md) — Ingest structural simulation data with mesh and load metadata.
- [pinneapple-suspension-kinematics](pinneapple-suspension-kinematics/SKILL.md) — Assess suspension elastokinematics under specified load cases.
- [pinneapple-vortex-domain-modeling](pinneapple-vortex-domain-modeling/SKILL.md) — Evaluate vortex-domain simulation or analysis.
- [pinneapple-lpm-openfoam-generation](pinneapple-lpm-openfoam-generation/SKILL.md) — Generate fixed-topology lid-driven cavity data for LPM training with OpenFOAM.
- [pinneapple-lpm-calculix-generation](pinneapple-lpm-calculix-generation/SKILL.md) — Generate linear-elastic C3D8 cantilever data for LPM training with CalculiX.
- [pinneapple-lpm-fenics-generation](pinneapple-lpm-fenics-generation/SKILL.md) — Generate linear-elastic cantilever data for LPM training with legacy FEniCS.

## Data and simulation campaigns (12)

- [pinneapple-parametric-simulation-factory](pinneapple-parametric-simulation-factory/SKILL.md) — Build a reproducible reference simulation campaign with design of experiments, geometry, solver, dataset and QC.
- [pinneapple-split-generalization-audit](pinneapple-split-generalization-audit/SKILL.md) — Audit group, temporal, parameter-band and fidelity splits for leakage and out-of-domain evidence.
- [pinneapple-active-learning](pinneapple-active-learning/SKILL.md) — Choose next expensive simulations using adaptive acquisitions, stop rules and multi-fidelity evidence.
- [pinneapple-astronomy-fits](pinneapple-astronomy-fits/SKILL.md) — Import/export FITS astronomy fields with sky coordinates, units, time and provenance.
- [pinneapple-doe-campaign-planning](pinneapple-doe-campaign-planning/SKILL.md) — Plan simulations to cover an admissible parameter space while avoiding duplicate completed runs.
- [pinneapple-lpm-case-pipeline](pinneapple-lpm-case-pipeline/SKILL.md) — Build geometry/mesh/DOE/solver case pipelines for native Large Physics Model campaigns.
- [pinneapple-ashton-dataset-intake](pinneapple-ashton-dataset-intake/SKILL.md) — Inspect and prepare ASHTON dataset cases.
- [pinneapple-dataset-physics-audit](pinneapple-dataset-physics-audit/SKILL.md) — Audit whether a dataset satisfies its claimed PDE and physical regime.
- [pinneapple-dataset-factory](pinneapple-dataset-factory/SKILL.md) — Produce curated datasets using the documented factory.
- [pinneapple-fluidsbench-dataset-selection](pinneapple-fluidsbench-dataset-selection/SKILL.md) — Select and audit a FluidsBench dataset.
- [pinneapple-lpm-parameter-sampling](pinneapple-lpm-parameter-sampling/SKILL.md) — Sample and fingerprint LPM campaign parameter points reproducibly.
- [pinneapple-lpm-dataset-staging](pinneapple-lpm-dataset-staging/SKILL.md) — Stage LPM datasets for downstream fitting.

## Models, operators and training (51)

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
- [pinneapple-bio-informed-modeling](pinneapple-bio-informed-modeling/SKILL.md) — Investigate a biology-informed modeling workflow.
- [pinneapple-potential-derivative-trees](pinneapple-potential-derivative-trees/SKILL.md) — Evaluate physical properties derived from a common potential.
- [pinneapple-dimensionless-dynamics](pinneapple-dimensionless-dynamics/SKILL.md) — Non-dimensionalize a dynamical model.
- [pinneapple-first-passage-time](pinneapple-first-passage-time/SKILL.md) — Estimate first-passage times in dynamical trajectories.
- [pinneapple-dynamics-toolkit-selection](pinneapple-dynamics-toolkit-selection/SKILL.md) — Choose a dynamical-system analysis method.
- [pinneapple-fokas-boundary-completion](pinneapple-fokas-boundary-completion/SKILL.md) — Evaluate Global Relation constraints for missing-boundary PINN data.
- [pinneapple-geometry-surrogate-selection](pinneapple-geometry-surrogate-selection/SKILL.md) — Compare surrogate families for varying geometries.
- [pinneapple-latent-physics](pinneapple-latent-physics/SKILL.md) — Evaluate learning dynamics in a reduced latent space.
- [pinneapple-model-library-discovery](pinneapple-model-library-discovery/SKILL.md) — Select a released model from the library by evidence tier.
- [pinneapple-model-zoo-evaluation](pinneapple-model-zoo-evaluation/SKILL.md) — Run the model-zoo load, predict, reference and validation sequence.
- [pinneapple-parameter-recovery](pinneapple-parameter-recovery/SKILL.md) — Recover unknown physical parameters from observations.
- [pinneapple-optimal-control-pde](pinneapple-optimal-control-pde/SKILL.md) — Compare Pontryagin and Bellman optimal-control formulations.
- [pinneapple-pretrained-expert-routing](pinneapple-pretrained-expert-routing/SKILL.md) — Route a problem to an appropriate pretrained expert.
- [pinneapple-scale-aware-ensembles](pinneapple-scale-aware-ensembles/SKILL.md) — Assess scale-aware ensemble predictions.
- [pinneapple-surrogate-pipeline](pinneapple-surrogate-pipeline/SKILL.md) — Execute a staged surrogate pipeline reproducibly.
- [pinneapple-symbolic-distillation](pinneapple-symbolic-distillation/SKILL.md) — Distill a learned model into a symbolic approximation.
- [pinneapple-trusted-latent-surrogate](pinneapple-trusted-latent-surrogate/SKILL.md) — Validate a surrogate using latent geometry and trust evidence.
- [pinneapple-lpm-design-space-training](pinneapple-lpm-design-space-training/SKILL.md) — Train one geometry-conditioned Large Physics Model across a supported design space.
- [pinneapple-lpm-campaign-schema](pinneapple-lpm-campaign-schema/SKILL.md) — Validate a strict LPM campaign configuration.
- [pinneapple-lpm-reference-training](pinneapple-lpm-reference-training/SKILL.md) — Train the fixed-topology LPM campaign reference surrogate.
- [pinneapple-lpm-native-trainer](pinneapple-lpm-native-trainer/SKILL.md) — Connect LPM campaign records to the native PINNeAPPle Trainer.
- [pinneapple-lpm-fit-stage](pinneapple-lpm-fit-stage/SKILL.md) — Inspect supported LPM fitting stage and diagnostics.
- [pinneapple-lpm-model-card](pinneapple-lpm-model-card/SKILL.md) — Create an evidence-linked LPM model card.

## Verification, validation and uncertainty (38)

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
- [pinneapple-check-power](pinneapple-check-power/SKILL.md) — Quantify whether physics checks detect meaningful errors.
- [pinneapple-check-power-matrix](pinneapple-check-power-matrix/SKILL.md) — Evaluate coverage of multiple checks against defect classes.
- [pinneapple-dynamics-early-warning](pinneapple-dynamics-early-warning/SKILL.md) — Evaluate early-warning indicators for regime changes.
- [pinneapple-requirement-verification](pinneapple-requirement-verification/SKILL.md) — Verify engineering requirements against explicit evidence.
- [pinneapple-spatial-sampling-compatibility](pinneapple-spatial-sampling-compatibility/SKILL.md) — Guard scientific comparisons against incompatible spatial sampling protocols.
- [pinneapple-metamorphic-physics-testing](pinneapple-metamorphic-physics-testing/SKILL.md) — Test physical invariance with transformed inputs.
- [pinneapple-physics-checks-ci](pinneapple-physics-checks-ci/SKILL.md) — Run physics regression tests alongside software CI.
- [pinneapple-pinn-solution-validation](pinneapple-pinn-solution-validation/SKILL.md) — Validate a trained PINN beyond training residual.
- [pinneapple-pipeline-leak-monitoring](pinneapple-pipeline-leak-monitoring/SKILL.md) — Evaluate leak detection and localization in crude-oil pipeline transients.
- [pinneapple-signed-trust-report](pinneapple-signed-trust-report/SKILL.md) — Create and verify a signed trust report.
- [pinneapple-solver-contract-check](pinneapple-solver-contract-check/SKILL.md) — Check solver input and result contracts.
- [pinneapple-spectral-fidelity](pinneapple-spectral-fidelity/SKILL.md) — Assess field predictions in spectral space.
- [pinneapple-trust-object](pinneapple-trust-object/SKILL.md) — Collect trust evidence into the canonical object.
- [pinneapple-trust-policy](pinneapple-trust-policy/SKILL.md) — Apply a declared trust policy to an engineering case.
- [pinneapple-uncertainty-sensitivity-study](pinneapple-uncertainty-sensitivity-study/SKILL.md) — Combine uncertainty propagation and sensitivity analysis.
- [pinneapple-uncertainty-lab](pinneapple-uncertainty-lab/SKILL.md) — Calibrate prediction intervals and route uncertain cases to reference solvers.
- [pinneapple-validation-loop](pinneapple-validation-loop/SKILL.md) — Iterate validation failures into corrective experiments.
- [pinneapple-external-field-certificate](pinneapple-external-field-certificate/SKILL.md) — Create a physics certificate for an external prediction field.
- [pinneapple-lpm-native-validation](pinneapple-lpm-native-validation/SKILL.md) — Create a native VeriPhysics validation case for an LPM campaign.
- [pinneapple-lpm-evidence-store](pinneapple-lpm-evidence-store/SKILL.md) — Preserve evidence artifacts from LPM training and validation.
- [pinneapple-lpm-stage-gates](pinneapple-lpm-stage-gates/SKILL.md) — Evaluate fail-closed LPM campaign data, holdout and publication gates.
- [pinneapple-lpm-evidence-approval](pinneapple-lpm-evidence-approval/SKILL.md) — Review LPM evidence approvals using the supported service contract.
- [pinneapple-lpm-distribution-shift](pinneapple-lpm-distribution-shift/SKILL.md) — Assess LPM external distribution shift using validation-only SHIFT corpora.
- [pinneapple-lpm-geometry-validity](pinneapple-lpm-geometry-validity/SKILL.md) — Reject invalid generated geometry before LPM dataset creation.
- [pinneapple-evidence-graph](pinneapple-evidence-graph/SKILL.md) — Construct a VeriPhysics evidence graph for engineering claims.
- [pinneapple-constitutive-j2-oracle](pinneapple-constitutive-j2-oracle/SKILL.md) — Compare history-dependent material behavior to a J2 reference oracle.
- [pinneapple-history-domain-expansion](pinneapple-history-domain-expansion/SKILL.md) — Plan evidence-backed expansion of a history-aware validated domain.
- [pinneapple-uncertainty-gate](pinneapple-uncertainty-gate/SKILL.md) — Translate measured uncertainty assessments into VeriPhysics evidence.

## Inverse problems and optimization (15)

- [pinneapple-inverse-problem-builder](pinneapple-inverse-problem-builder/SKILL.md) — Build inverse problems from solver results, PINNs, surrogate artifacts or callables and actual measurements.
- [pinneapple-inverse-method-selection](pinneapple-inverse-method-selection/SKILL.md) — Choose an inverse estimator after testing structural and practical identifiability.
- [pinneapple-verified-inverse-design](pinneapple-verified-inverse-design/SKILL.md) — Generate constrained candidate designs with surrogates and verify higher-fidelity feasibility and manufacturability.
- [pinneapple-design-space-exploration](pinneapple-design-space-exploration/SKILL.md) — Explore design space with DOE, global sensitivity, Pareto feasibility and objective constraints.
- [pinneapple-bayesian-optimization](pinneapple-bayesian-optimization/SKILL.md) — Optimize expensive engineering objectives with bounded Bayesian optimization and measured reference-call budget.
- [pinneapple-boundary-observation-operator](pinneapple-boundary-observation-operator/SKILL.md) — Map field models to Dirichlet values and Neumann normal derivatives at measured boundary sensors.
- [pinneapple-engineering-reasoning](pinneapple-engineering-reasoning/SKILL.md) — Trace engineering requirements to computed failure modes, countermeasures and checked design decisions.
- [pinneapple-topology-optimization](pinneapple-topology-optimization/SKILL.md) — Run constrained SIMP density topology optimization with filtering/projection and verified sensitivities.
- [pinneapple-intent-to-design](pinneapple-intent-to-design/SKILL.md) — Convert a design intent into explicit variables and constraints.
- [pinneapple-design-study-comparison](pinneapple-design-study-comparison/SKILL.md) — Compare distinct engineering design study approaches.
- [pinneapple-fisher-information](pinneapple-fisher-information/SKILL.md) — Evaluate parameter information in dynamical observations.
- [pinneapple-engineering-design-optimization](pinneapple-engineering-design-optimization/SKILL.md) — Optimize a parameterized engineering design.
- [pinneapple-gradient-aware-design-comparison](pinneapple-gradient-aware-design-comparison/SKILL.md) — Compare gradient, evolutionary and Bayesian design methods on equal budgets.
- [pinneapple-quality-diversity-search](pinneapple-quality-diversity-search/SKILL.md) — Explore diverse feasible engineering solutions.
- [pinneapple-sensitivity-lab](pinneapple-sensitivity-lab/SKILL.md) — Screen and freeze input parameters using the sensitivity lab.

## Digital twins and control (9)

- [pinneapple-sensor-assimilation](pinneapple-sensor-assimilation/SKILL.md) — Align sensor streams and validate state estimation/filter updates against independent reference trajectories.
- [pinneapple-hierarchical-twins](pinneapple-hierarchical-twins/SKILL.md) — Compose multi-rate digital twin components through typed ports with retained evidence.
- [pinneapple-component-library](pinneapple-component-library/SKILL.md) — Select engineering components and connect validated process elements with typed ports.
- [pinneapple-control-simulation](pinneapple-control-simulation/SKILL.md) — Analyze and tune simulated feedback loops using stability, controllability, margins and reference trajectories.
- [pinneapple-twin-commissioning](pinneapple-twin-commissioning/SKILL.md) — Commission an end-to-end digital twin workflow.
- [pinneapple-twin-library-selection](pinneapple-twin-library-selection/SKILL.md) — Find an appropriate reusable digital twin template.
- [pinneapple-wear-twin-reproduction](pinneapple-wear-twin-reproduction/SKILL.md) — Recreate a wear-monitoring digital twin from reference data.
- [pinneapple-stirred-reactor-twin](pinneapple-stirred-reactor-twin/SKILL.md) — Build a research stirred-reactor twin workflow.
- [pinneapple-scalar-surrogate-twin](pinneapple-scalar-surrogate-twin/SKILL.md) — Verify scalar surrogate predictions and expose a restricted twin page.

## Visualization (9)

- [pinneapple-field-visualization](pinneapple-field-visualization/SKILL.md) — Render scalar/vector/tensor fields and trajectories and verify exported data-backed visualization artifacts.
- [pinneapple-blender-threejs](pinneapple-blender-threejs/SKILL.md) — Export physics fields and trajectories to Three.js, Blender, GLB/PLY or supported Unity workflows.
- [pinneapple-cinematic-flow](pinneapple-cinematic-flow/SKILL.md) — Render a reproducible scientific flow animation.
- [pinneapple-headless-rendering](pinneapple-headless-rendering/SKILL.md) — Render scientific assets without an interactive display.
- [pinneapple-omniverse-simready-integration](pinneapple-omniverse-simready-integration/SKILL.md) — Assess the USD live-link integration and Cosmos plausibility checks.
- [pinneapple-postprocessing-gallery](pinneapple-postprocessing-gallery/SKILL.md) — Select scientific postprocessing for a result field.
- [pinneapple-field-rendering](pinneapple-field-rendering/SKILL.md) — Render scalar and vector scientific fields faithfully.
- [pinneapple-twin-browser-assets](pinneapple-twin-browser-assets/SKILL.md) — Prepare 3D twin assets for browser display.
- [pinneapple-twin-simready-assets](pinneapple-twin-simready-assets/SKILL.md) — Prepare simulation-ready digital twin assets.

## Scientific research (10)

- [pinneapple-scientific-discovery](pinneapple-scientific-discovery/SKILL.md) — Fit candidate governing equations with SINDy/PDE-FIND and test dimensional consistency and held-out generalization.
- [pinneapple-autonomous-physics-lab](pinneapple-autonomous-physics-lab/SKILL.md) — Plan a scientific loop over a costly reference simulator with a fixed mission, evidence and experiment budget.
- [pinneapple-physics-world-model](pinneapple-physics-world-model/SKILL.md) — Prepare physics-consistent frame datasets and assess world-model or sim-to-real adapter outputs.
- [pinneapple-futures-lab-study](pinneapple-futures-lab-study/SKILL.md) — Structure a hypothetical scientific investigation.
- [pinneapple-physics-ai-atlas](pinneapple-physics-ai-atlas/SKILL.md) — Navigate the Physics AI atlas for engineering research.
- [pinneapple-identifiability-analysis](pinneapple-identifiability-analysis/SKILL.md) — Test identifiability before inverse calibration.
- [pinneapple-observatory-reproduction](pinneapple-observatory-reproduction/SKILL.md) — Reproduce the documented astronomical observatory view and orbit-surrogate checks.
- [pinneapple-physics-library-discovery](pinneapple-physics-library-discovery/SKILL.md) — Discover governing equations and physical reference models.
- [pinneapple-related-work-reproduction](pinneapple-related-work-reproduction/SKILL.md) — Reproduce physics AI results from related work.
- [pinneapple-scientific-workflow](pinneapple-scientific-workflow/SKILL.md) — Structure a scientific analysis using supported library tools.

## Benchmark protocols (11)

- [pinneapple-airfrans-submission](pinneapple-airfrans-submission/SKILL.md) — Run a reproducible AirfRANS model campaign for official FluidsBench scoring and packaging.
- [pinneapple-vehicle-crash-field-benchmark](pinneapple-vehicle-crash-field-benchmark/SKILL.md) — Benchmark vehicle surface-pressure and structural crash dynamics field surrogates with geometry holdouts.
- [pinneapple-fluidsbench-scoring](pinneapple-fluidsbench-scoring/SKILL.md) — Map native CFD-surrogate outputs to official FluidsBench scoring support and build validated result packages.
- [pinneapple-fluidsbench-leaderboard-mapping](pinneapple-fluidsbench-leaderboard-mapping/SKILL.md) — Map local evaluation results to benchmark leaderboard definitions.
- [pinneapple-geotokens-result-reproduction](pinneapple-geotokens-result-reproduction/SKILL.md) — Reproduce reported geometry-token benchmark results.
- [pinneapple-near-random-forecasting](pinneapple-near-random-forecasting/SKILL.md) — Check forecast performance against near-random baselines.
- [pinneapple-bring-own-surrogate-experiment](pinneapple-bring-own-surrogate-experiment/SKILL.md) — Create a filed open surrogate experiment from your own simulations.
- [pinneapple-benchmark-execution](pinneapple-benchmark-execution/SKILL.md) — Run a published library benchmark reproducibly.
- [pinneapple-surrogates-arena-regime-study](pinneapple-surrogates-arena-regime-study/SKILL.md) — Compare surrogate performance by physical regime via the documented arena gateway.
- [pinneapple-validation-check-arena](pinneapple-validation-check-arena/SKILL.md) — Evaluate validation checks against controlled physical defects.
- [pinneapple-validation-gallery](pinneapple-validation-gallery/SKILL.md) — Reproduce selected validation-gallery cases.

## Engineering domain workflows (24)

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
- [pinneapple-experiment-contribution](pinneapple-experiment-contribution/SKILL.md) — Add a reproducible experiment to the library.
- [pinneapple-agent-physics-study](pinneapple-agent-physics-study/SKILL.md) — Turn an agent request into a bounded physics study.
- [pinneapple-ci-without-actions](pinneapple-ci-without-actions/SKILL.md) — Run repository validation when hosted Actions is unavailable.
- [pinneapple-colab-reproduction](pinneapple-colab-reproduction/SKILL.md) — Run a documented Colab example reproducibly.
- [pinneapple-design-report](pinneapple-design-report/SKILL.md) — Assemble a traceable engineering design report.
- [pinneapple-engineering-problem-contract](pinneapple-engineering-problem-contract/SKILL.md) — Formalize an engineering problem contract.
- [pinneapple-industrial-preset-selection](pinneapple-industrial-preset-selection/SKILL.md) — Select a supported industrial workflow preset.
- [pinneapple-intent-to-study](pinneapple-intent-to-study/SKILL.md) — Convert problem intent into a reproducible study.
- [pinneapple-run-reproduction](pinneapple-run-reproduction/SKILL.md) — Reproduce an earlier simulation or training run.
