"""Which PINNeAPPle capabilities are flow nodes, and why the others are not.

:func:`coverage` walks every ``pinneapple*`` package and every module under it, at any depth, maps the registered node
types onto them (by the library calls each node declares) and attaches a curated reason (:data:`REASONS`) to whatever
has no node. ``python -m pinneapple_flow coverage -o docs/flow_studio/COVERAGE.md`` writes the table (git-ignored: the
docs build generates it, ``tools/gen_flow_docs.py``) and exits 1 when a module that owes one has neither a node nor a
reason.

The row set is the whole tree so that a deep module is visible; the rows that *owe* a node or a reason are the
first-level ones (as before) and every module the frozen core API lists in ``api/core.json``, however deep it sits
(#1883: ``pinneapple_physics.pinn_solver.compiler.integral_kinds`` introduced an equation family four levels down and
the one-level sweep never saw it). A module deeper than that, which neither the core API nor a node reaches, is an
implementation detail of the package above it and is reported without one.
"""
from __future__ import annotations

import json
import pkgutil
import re
from pathlib import Path

from pinneapple_core._repo_paths import checkout_root, source_root

ROOT = checkout_root(__file__, 1)
CORE_SNAPSHOT = ROOT / "api" / "core.json"

# package or package.module -> why there is no node (or "covered by <node types>" when the coverage is indirect)
REASONS: dict[str, str] = {
    "pinneapple_atlas": "scientific metadata index and provenance infrastructure; read-only discovery, not an executable physics flow node",
    "pinneapple_atlas.cli": "scientific metadata index and provenance infrastructure; read-only discovery, not an executable physics flow node",
    "pinneapple_atlas.connectors": "scientific metadata index and provenance infrastructure; read-only discovery, not an executable physics flow node",
    "pinneapple_atlas.core": "scientific metadata index and provenance infrastructure; read-only discovery, not an executable physics flow node",
    "pinneapple_atlas.extra_sources": "scientific metadata index and provenance infrastructure; read-only discovery, not an executable physics flow node",
    "pinneapple_atlas.inventory": "scientific metadata index and provenance infrastructure; read-only discovery, not an executable physics flow node",
    "pinneapple_atlas.ontology": "scientific metadata index and provenance infrastructure; read-only discovery, not an executable physics flow node",
    "pinneapple_atlas.reconcile": "scientific metadata index and provenance infrastructure; read-only discovery, not an executable physics flow node",
    "pinneapple_atlas.store": "scientific metadata index and provenance infrastructure; read-only discovery, not an executable physics flow node",
    "pinneapple_atlas.sync": "scientific metadata index and provenance infrastructure; read-only discovery, not an executable physics flow node",
    # design spaces, not calls: a family is a reference plus the bounds it is valid over, and the pipeline that turns
    # one into a dataset and a model is a command line (python -m pinneapple_neural.lpm_pipeline), not a form call
    "pinneapple_neural.lpm_families": "design-space families (a reference and its bounds), consumed by the lpm "
                                      "pipeline command line rather than called by a node",
    "pinneapple_neural.lpm_families_3d": "the same design spaces in three dimensions; consumed by the lpm pipeline "
                                         "command line rather than called by a node",
    "pinneapple_neural.lpm_families_space": "the space and propulsion design spaces (thermal shield, cryogenic tank, "
                                            "radiator panel, sloshing); consumed by the lpm pipeline command line",
    "pinneapple_neural.lpm_families_multiphysics": "the coupled design spaces (conjugate heat, aeroelasticity, "
                                                   "consolidation, thermal stress); consumed by the same command line",
    "pinneapple_neural.lpm_pipeline": "the dataset / fit / card pipeline, run as a command line: its stages are "
                                      "driven by run() and train(), which take a design space, not a form",
    "pinneapple_neural.lpm_families_programme": "the first programme of twenty design spaces; consumed by the lpm "
                                                "pipeline command line rather than called by a node",
    "pinneapple_neural.lpm_families_advanced": "the second programme of twenty design spaces; same consumer",
    "pinneapple_neural.lpm_families_solver": "the two design spaces whose reference is a solver (OpenFOAM for the "
                                              "channel bump, CalculiX for unilateral contact); consumed by the lpm "
                                              "pipeline and the campaign queue",
    "pinneapple_neural.lpm_families_industry": "the five industrial design spaces; same consumer",
    "pinneapple_neural.lpm_equations": "the LaTeX of each family's governing equation: text the report renders, with "
                                       "no behaviour to cover",
    "pinneapple_neural.lpm_meshes": "the mesh primitives a family writes its body with (grids, welds, volumes); "
                                    "exercised through the families that build a mesh, not by a node",
    "pinneapple_neural.lpm_stages": "the five stages split out of the pipeline (dataset, fit, space, gates, trust); "
                                    "driven by the lpm pipeline command line",
    "pinneapple_neural.lpm_encoders": "the four geometry representations a model can condition on (DeepSets, shape "
                                      "profile, graph spectrum, message passing); selected by the `encoder` argument "
                                      "of the pipeline and compared by benchmarks.lpm_encoder_compare",
    "pinneapple_neural.lpm_real_reservoir": "a campaign of ours (SPE10 no OPM Flow) read back from its dataset: a "
                                            "design space, consumed by the same command line",
    "pinneapple_neural.lpm_real_data": "a published simulation campaign read through the dataset loader; its gates "
                                       "report what passed, which data_gates() prints outside a node",
    # the catalogue surfaces: a table about the families (what each one is, what it costs, which route answers it) and
    # the two callers that read it. The behaviour is reached through the API and the report, not by a flow node.
    "pinneapple_neural.lpm_fidelity": "the fidelity inventory, one verdict per design space (whether the reference is "
                                      "worth replacing), read by the routes, the report and the queue rather than "
                                      "called by a node of its own",
    "pinneapple_neural.lpm_routes": "the route table -- calculator, solver or surrogate for each family, with the cost "
                                    "the recipe measured; it answers a question about the catalogue, not a case",
    "pinneapple_neural.lpm_direct": "the direct path (run the reference for one project, no model in between), reached "
                                    "as a command line and by the API's catalogue route, which owns its own node",
    "pinneapple_neural.lpm_jobs": "the worker behind the API's job queue (`python -m pinneapple_neural.lpm_jobs`): it "
                                  "consumes work the API wrote to disk, so it is a process, not a call a node makes",
    "pinneapple_neural.lpm_roadmap": "68 candidate design spaces with their solver, cost and phase: a data table the "
                                     "catalogue is read against, with no computation to cover",
    "pinneapple_neural.lpm_shift_wing": "the outside check: the SHIFT-Wing corpus read into design specs, consumed by "
                                        "the pipeline command line and the campaign; the flow that measures it is "
                                        "benchmarks/lpm_shift_wing.py",
    "pinneapple_neural.lpm_surrogates": "the eight industrial bodies whose field costs hours: a list of what a "
                                        "surrogate buys, read by the queue and the report to order the campaign",
    "pinneapple_neural.lpm_case": "the case layer of the campaign (geometry, named surfaces, materials, mesh, DOE, the "
                                  "OpenFOAM case writer, the CalculiX deck writer and the isolated per-case runner): it "
                                  "is consumed by the LPM pipeline and by `python -m "
                                  "pinneapple_neural.lpm_case.runner`, not called by a form node; the geometry/mesh work "
                                  "it reuses lives in pinneapple_design, the polyMesh/deck readers in "
                                  "pinneapple_data.cae, and the solvers it drives are external binaries",
    "pinneapple_data.ashton": "the Ashton automotive corpus as a package: the behaviour lives in its catalog, loader, "
                              "benchmark and trust modules, each with the reason it gives; the package name is a "
                              "namespace, so a node of its own would carry a dataset path and nothing else",
    # compatibility shims and infrastructure
    "pinneapple_models": "shim: re-exports pinneapple_neural.architectures (covered there)",
    "pinneapple_train": "shim: re-exports pinneapple_neural.trainer (covered there)",
    "pinneapple_solvers": "shim: re-exports pinneapple_simulation.numerical_solvers (covered there)",
    "pinneapple_physics.relativity": "the Alcubierre metric and what it costs (#376): the shape function, the York "
                                     "time, the Einstein tensor of the metric as written, the null energy condition "
                                     "searched over directions, and the total negative energy. It is a measurement of "
                                     "one static geometry, not a step of a flow -- there is nothing to feed a node "
                                     "with, and the output is a verdict about the design, which is what "
                                     "examples/warp_drive reports",
    "pinneapple_physics.maritime": "the sea state and what it does to a vessel (#364): the JONSWAP/PM spectra with the "
                                   "significant height fixed by their own integral, the spectral evolution with a "
                                   "horizon, the 2-D free-surface section problem solved for added mass, damping and "
                                   "excitation, the motions that follow, the quasi-static mooring catenary and the "
                                   "operability verdict with the confidence it was measured to have. It is a chain of "
                                   "measurements over a record and a geometry, not a pipeline of node-sized steps: the "
                                   "steps are one library call each and what the example argues is the window and its "
                                   "confidence, which is what examples/maritime_operability reports",
    "pinneapple_physics.multirotor": "flight safety for a multirotor (#335): the BEMT rotor, the 6-DoF airframe with "
                                    "its battery, the injected faults, the cascaded controller, the Newton-Euler "
                                    "residual and the detectors that are compared with it. It is a closed loop in "
                                    "time -- fly, measure, diagnose -- and its unit is a flight, not a call: a flow "
                                    "node would have to run the whole campaign inside one evaluation, which is what "
                                    "examples/multirotor_flight does",
    "pinneapple_physics.terraform": "terraforming Mars (#374): the zonal energy balance with Mars' own orbit, the CO2 "
                                    "frost point that pins the cap, the published reservoirs, and the ensemble whose "
                                    "spread is the answer. It is a planet integrated in time -- the state advances "
                                    "itself, band by band, and what comes out is a verdict and a trust horizon, not "
                                    "a field a downstream step would consume: a flow node would have to run the "
                                    "whole model inside one evaluation, which is what examples/mars_terraform does",
    "pinneapple_physics.pretrained": "the door a model trained somewhere else comes in through (#348): the registry of "
                                     "open models with their licence, the adapters that load one (WeatherBench2, a "
                                     "torch checkpoint, a local array archive, the Hugging Face Hub) and the wrap that "
                                     "returns a PhysicsEnsemble Expert. It is what the ensemble step is given, not a "
                                     "step of its own: a node here would duplicate the ensemble node it feeds",
    "pinneapple_physics.domain_checks": "the checks a domain asks of any field without a reference (#348): the part of "
                                        "a 6-hour change advection does not explain, the drift of a conserved total, "
                                        "water on terrain (HAND and an admissible flood mask) and frame-to-frame "
                                        "continuity. They are attachable to PhysicsEnsemble(prediction_checks=...), "
                                        "which is the node that weights the experts; alone they judge a prediction",
    "pinneapple_physics.hemodynamics": "pressure and wall shear stress from 4D-flow MRI (#362): the Womersley closed "
                                       "form of a straight artery, an acquisition synthesised from it at the "
                                       "resolution the modality has, an ensemble of axisymmetric Navier-Stokes "
                                       "PINNs, and the errors both against each other. It is a benchmark with a "
                                       "verdict -- how far the answer is from the closed form at this voxel size "
                                       "and this noise -- and its unit is a phantom case trained to convergence, "
                                       "not a call: a node would hide the training inside one evaluation, which is "
                                       "what examples/hemodynamics_4dflow reports",
    "pinneapple_physics.embedded": "the export path of #350: the model, its physics residual and its measurement check "
                                   "as one ONNX graph with a fixed-size state and no control flow, plus the runtime "
                                   "that measures the latency. It is how the ensemble node leaves the workstation, not "
                                   "a step of the graph -- a node here would be the deployment of another node",
    "pinneapple_physics.embedded_flight": "the drone of #335 in the same graph as the field model: one RK4 step of the "
                                         "6-DoF airframe over the BEMT rotor table, the Newton-Euler channels and the "
                                         "sensor check, exported as one ONNX file. It is the deployment of the "
                                         "multirotor node, not a step: a node here would duplicate the flight the "
                                         "multirotor node already flies, with the file as an intermediate",
    "pinneapple_physics.embedded_bridge": "the contract between the embedded graph and a flight stack: a fixed 69-byte "
                                          "frame of active model, trust horizon and suspect sensor, with a CRC and a "
                                          "publish/subscribe double. It carries the output of the embedded node to a "
                                          "vehicle; there is nothing to compute, so there is no node to wire",
    "pinneapple_physics.pipeline_leak": "leak detection on a buried line (#358): the method of characteristics with a "
                                        "hole as an internal boundary condition, the sampled and quantised transmitters "
                                        "that watch it with their faults injected, and the detector that says hole, "
                                        "instrument or unrecorded manoeuvre. Its unit is a record of normal operation "
                                        "judged -- delay, position, alarms per hour -- not a call, and what it needs "
                                        "before it can decide is a nominal transient and a stretch of quiet to "
                                        "calibrate on, which is what examples/pipeline_leak builds",
    "pinneapple_orchestration": "pipeline wiring for Prefect; flows are orchestrated by pinneapple_flow itself",
    "pinneapple_analysis.trust.certificate": "verification as a service (#341): it takes somebody else's prediction and "
                                            "returns the certificate of what the physics says about it -- the "
                                            "residuals, the units, the boundary and positivity violations, the domain "
                                            "gate and, per check, the limit it was judged against and where that "
                                            "number came from. It is the judgement of a field a step already "
                                            "produced, like the trust record it embeds; a node here would have to be "
                                            "fed by the node that made the prediction, and would disagree with it",
    "pinneapple_plugins": "the plugin contract and its loader: what an installed package may contribute and whether it "
                          "works on this machine. It decides which steps exist and reports on them; it is not a step",
    "pinneapple_plugins.contract": "the declarations a plugin makes (name, contract version, requirements, "
                                   "capabilities) and the version check: a type a loader validates, not a computation",
    "pinneapple_plugins.discovery": "reading the 'pinneapple.plugins' entry-point group from distribution metadata: it "
                                    "finds what is installed, without importing it",
    "pinneapple_plugins.manager": "loading, recording and diagnosing plugins (list, inspect, doctor, enable, disable): "
                                  "the state of the platform, which 'pinneapple plugins' reports",
    "pinneapple_plugins.cli": "the 'pinneapple plugins' command line: a front end over the manager, like Flow Studio",
    "pinneapple_neural.model_provider": "one interface over the doors a trained model arrives through (PyTorch, "
                                        "TorchScript, ONNX, JAX, PhysicsNeMo, Hugging Face): it opens a saved file "
                                        "and hands back a model with its provenance, which is what a comparison reads "
                                        "rather than a computation step",
    "pinneapple_mcp": "the MCP server for coding agents (a protocol front end, like Flow Studio)",
    "pinneapple_mcp.study": "bounded numerical study exposed through MCP; not a separate Flow node",
    "pinneapple_flow": "this package",
    "pinneapple_simulation.cfd_direct": "the runners and verdict rule of one research campaign "
                                        "(docs/research/cfd_direct_from_stl.md), run by "
                                        "examples/cfd_direct_from_stl/run.py; the solvers it compares are library "
                                        "calls of their own (immersed.flow, numerical_solvers.taylor_hood, "
                                        "lbm_tunnel)",
    "pinneapple_stability": "what the library promises (core vs experimental); metadata, not a computation step",
    "pinneapple_registry": "artifact store and model gateway services (deployment, not a computation step)",
    "pinneapple_security": "integrity, signing, web security and audit (infrastructure used by the apps)",
    "pinneapple_core.service": "job queue / API keys of the app servers (infrastructure)",
    "pinneapple_core.errors": "what a failure tells you to do about it: the action is carried by the exception, not "
                              "computed by a step of a flow",
    "pinneapple_core.run_record": "the record of one run and the command that redoes it: it is what a run leaves "
                                  "behind, not a step inside one",
    "pinneapple_flow.reproducibility": "the record of a finished flow run and its reproducer: it re-runs a saved "
                                       "document to compare it with what was recorded, which is a check on a run, "
                                       "not a step of one",
    "pinneapple_hub.experiment_card": "a model card generated from an experiment record and validated: it is the "
                                      "document a model is published with, built from the record of a run rather "
                                      "than being a step of one",
    "pinneapple_analysis.verification.asme_vv20": "the ASME V&V 20 validation of one number against one datum, and "
                                                  "the V&V 40 credibility block: it is a report a reviewer reads, "
                                                  "built from a mesh study and a data point, not a step of a flow",
    "pinneapple_analysis.bayesopt": "the loop that decides which simulation to run next (Bayesian optimization with "
                                    "constraints): it chooses the calls a campaign makes, it is not one of them",
    "pinneapple_data.regimes": "which bands of Reynolds, Mach and the other dimensionless numbers a dataset reaches: "
                               "it is part of the dataset audit, a check on the data before a flow runs on it",
    "pinneapple_simulation.cfd_validation": "the classical validation cases, their published tables and the solver "
                                            "runs measured against them (#272, #265, #294, #494): verification "
                                            "evidence a reviewer reads, and a study of hours of OpenFOAM per case, "
                                            "not a step of a flow",
    "pinneapple_data.benchmark_suites": "the published freestream conditions of a public validation suite (NASA "
                                        "TMR), read as the input of that same audit: a reference table, not a step "
                                        "of a flow",
    "pinneapple_analysis.trust.corrections": "a reviewer's correction stored as a rule and run as a check of the "
                                             "trust report: it is the record of what an engineer decided, cited by "
                                             "the report, not a computation step of a flow",
    "pinneapple_analysis.trust.flow_card": "mass and energy conservation and the boundary-condition violation "
                                           "measured on a predicted field: it is a check of a result against the "
                                           "physics its spec states, like the scalar card next to it",
    "pinneapple_analysis.inverse_problems.recovery": "a recovered parameter with an interval, a warning when the "
                                                     "data cannot separate it from another, and the coverage that "
                                                     "interval was measured to have: it is the evidence a calibration "
                                                     "is reported with, not a step of a flow",
    "pinneapple_analysis.registry": "the registry of the algorithms this deployment runs, with source and verification "
                                    "state: a flow reads it as the provenance of a result, not as a step of its own",
    "pinneapple_analysis.condition": "what the scales and the loss weights should be before a run starts: it "
                                     "answers a question about the setup of a problem, and the training node "
                                     "consumes the numbers -- the run it changes is the node's, not this",
    "pinneapple_analysis.linalg": "the linear-algebra layer the steps above are built from: an operator, a POD basis, "
                                  "a spectrum, a condition estimate and an adjoint derivative are what a node calls "
                                  "inside its own computation, not a computation a flow chooses to run -- the "
                                  "reduced-order and sensitivity nodes are the steps that use them",
    "pinneapple_physics.dimensions": "a dimensional check of one equation before training: it reads a statement and "
                                     "reports which term broke the units, which is a review of a problem rather "
                                     "than a step of a flow",
    "pinneapple_physics.constraint_engine": "one Constraint object applied at the three places a response can break a "
                                            "limit -- the trainer's penalty, the optimizer's ineq/eq and the deploy "
                                            "guard's refusal (#221), with one residual arithmetic behind all three: "
                                            "it is the rule those steps apply, not a step that runs on its own; the "
                                            "count of violations over an ensemble is read by the decision report",
    "pinneapple_physics.experiments": "reproducing a recorded run (reproduced / divergent / refused): the definition "
                                      "of the three outcomes, read by pp.experiments rather than placed in a flow",
    # modules the public-API scan finds nothing to wrap in, with the reason read off what they are for
    "pinneapple_data.multifidelity": "the two-fidelity models -- pairing the cheap and expensive values of the same "
                                     "design, the kernel-ridge correction, and the learning curves over scalar targets "
                                     "and over a whole field; they take the corpus's arrays and fitted pairs as "
                                     "objects, so a flow form cannot hold their inputs",
    "pinneapple_data.graph": "the module builds the Graph objects the graph networks train on, from arrays and from "
                             "simulation records; a Graph is not something a flow's parameter form holds, so the "
                             "node that trains a graph model builds it inside the node",
    "pinneapple_analysis.fidelity": "the choice between the surrogate and the solver for each request (#161), with "
                                    "the reason kept in the request's record: it is the router a flow calls, not a "
                                    "computation a node performs",
    "pinneapple_analysis.events": "the scorer of an event against a set of forecasts (#351) -- the event kinds, the "
                                  "confusion matrix and the lead time, and the Brier decomposition of an ensemble: it "
                                  "grades what a campaign produced, so it runs on the forecasts the flow wrote, after "
                                  "the flow, and has nothing to feed a node with",
    "pinneapple_analysis.multifidelity_workflow": "the two data levels of #35 as one workflow -- a nested design, the "
                                                  "co-kriging model against a high-fidelity-only one at equal cost, "
                                                  "and the break-even that decides whether the cheap level pays: it is "
                                                  "the study a campaign runs before it buys solver time, so it chooses "
                                                  "the calls rather than being one of them",
    "pinneapple_data.adaptive_sampling": "the loop that decides which simulation to run next (multi-signal adaptive "
                                         "sampling of #209): it chooses the calls a campaign makes, it is not one of "
                                         "them, in the same way as pinneapple_analysis.bayesopt",
    "pinneapple_analysis.surrogate_loop": "the same loop behind a verification budget (#297): it searches on the "
                                          "surrogate, sends the most promising and most uncertain designs to the "
                                          "solver, refits and stops when the verified optimum settles, so it chooses "
                                          "the calls a campaign makes rather than being one of them -- the reason "
                                          "pinneapple_data.adaptive_sampling already gives",
    "pinneapple_physics.active_design": "the same loop behind the option it is reached by (Experiment(active=...) in "
                                        "#34 and #153): it spends a budget of solver runs over the problem's design "
                                        "box and records why, which chooses the calls a flow makes instead of being "
                                        "one of them -- the reason pinneapple_data.adaptive_sampling already gives",
    "pinneapple_data.schema": "the data contract a bundle carries -- manifest, fields, locations, units, gates; it "
                              "is a type the adapters fill and the gates read, not a computation step of its own",
    "pinneapple_data.split_artifact": "the split written down -- indices, seed, the digest of the data they apply to, "
                                      "the groups, the regime bands and the normalizer fitted on the training rows; a "
                                      "node would carry only the file path and the part it wants",
    "pinneapple_data.case_provenance": "fills a bundle's provenance from the files a solver left behind (the parsed "
                                       "controlDict, materials, mesh counts, hashed inputs, solver version); it is "
                                       "what a dataset writer calls, not a physics step of its own",
    "pinneapple_data.dataindex": "the index over a collection of datasets -- which are the same data, which are "
                                 "broken, which version each one is, which licence is not an identifier; it reads and "
                                 "reports, never computes, so a node would carry only the root path",
    "pinneapple_data.fieldstore": "the container as a parameter -- one interface to write and read a bundle as hdf5, "
                                  "zarr, vtk, parquet or the native directory, each declaring what it holds and what "
                                  "a third-party reader sees; a flow's node already names the data it reads, so a "
                                  "node of its own would carry the store and the path as its only parameters",
    "pinneapple_data.astro": "the yt reader (#515): one Enzo/FLASH/RAMSES/GADGET/Athena++ output as a "
                             "PhysicalSample, which is the data step the flows already have a node for; a node of its "
                             "own would carry the dataset path and the yt install as parameters",
    "pinneapple_simulation.events": "an event-driven integrator whose inputs are Python callables (the right-hand "
                                    "side and the actions): a flow's parameter form cannot hold them, so a node that "
                                    "runs a case defines its events inside the node",
    "pinneapple_simulation.launch": "ascent trajectories for the launch vertical: the flight profile, its atmosphere "
                                    "and its visuals are arranged by examples/rocket_launch, which no node wraps",
    "pinneapple_core.ontology": "the formal types a problem, a dataset manifest and a model card are all filled into, "
                                "and the JSON schema they are published with (#204): it is the vocabulary the steps "
                                "speak, not a step of its own",
    "pinneapple_neural.hybrid_closure": "the closure arrangement of the #211: a base model plus a learned residual. "
                                        "A flow node would carry a torch training run whose base is a callable, "
                                        "which is what the pinn / train nodes already do",
    "pinneapple_core.series": "downsampling of long series for charts and JSON payloads (presentation helper the "
                              "apps and data reports use, not a computation step)",
    "pinneapple_core.onboarding": "the first hour: doctor / recommend / card / new run before a problem "
                                  "exists, and the solves they print are solve nodes",
    "pinneapple_core.workflows": "the execution engine every flow runs on",
    "pinneapple_core.distributed": "parallel execution around the steps that already have nodes: a sweep runs many "
                                   "solve / simulation nodes, and a flow step is one process by design",
    "pinneapple_core.artifact": "the container a result travels in, not a computation step: the solve / train nodes "
                                "produce what pp.save writes, and a flow step returns its result instead of a file",
    "pinneapple_core.registry": "the name -> object map a plugin registers into, not a step: a registered solver is "
                                "run by the solve nodes and a registered preset by the problem nodes, exactly as before",
    "pinneapple_problemdesign": "conversational problem design with an external LLM agent; the planner and "
                                "problem.generic cover the same ground offline",
    "pinneapple_quantum": "needs a quantum SDK (Qiskit / PennyLane), not installed by the flow extra",
    "pinneapple_worldmodel": "foundation-model training at GPU scale; no CPU-sized entry point",
    "pinneapple_perception": "image / video / audio inputs: no media port type in the flow schema yet",
    "pinneapple_blender": "needs Blender's bpy; viz.render uses it when installed",
    "pinneapple_twin3d": "3-D twin scene server; viz.field3d gives the in-studio 3-D view",
    "pinneapple_hub": "Hugging Face Hub transfers (network access and credentials, not a computation step)",
    "pinneapple_hub.verified_card": "trains or loads a model and issues its model card (a publication step, served "
                                    "by apps/governed_card); the guardrail it runs is reached by the check nodes",
    "pinneapple_hub.library": "the Hub's catalogue of ready-made items (index, snippets, composer); it lists these "
                              "nodes rather than adding steps",
    "pinneapple_catalog": "method / resource catalogue with license gates (read by the planner and docs)",
    "pinneapple_decision": "experiment-selection loop driven by an LLM backend; the planner covers routing",
    "pinneapple_arena": "YAML benchmark campaigns (long runs); single benchmark runs are benchmark.arena nodes",
    "pinneapple_arena.showcase": "one fixed four-architecture Burgers comparison (minutes of training) served by "
                                 "apps/model_benchmarking; single benchmark runs are benchmark.arena nodes",
    "pinneapple_arena.pointwise": "the PINNeAPPle Arena app's training protocol (minutes-long multi-architecture experiments run by apps/pinn_arena); single trainings are pinn / solve nodes",
    "pinneapple_arena.external": "references to third-party libraries run through their own packages (mostly not installed); not a computation step of a flow",
    "pinneapple_pdb": "dataset builder for benchmark publication (sharding, upload)",
    "pinneapple_veriphysics": "report layer over results; decision records + export.report cover it here",
    "pinneapple_pipeline": "sequences the steps a flow already has (lib.doe.design, lib.solve.preset, "
                           "lib.model.architecture, export.*) into one run of reference solves, training, gates and "
                           "export: it orchestrates nodes rather than computing one. Run it from Python or with "
                           "`python -m pinneapple.pipeline run experiment.yaml`",
    "pinneapple.pipeline": "the facade of pinneapple_pipeline under the pp namespace (see pinneapple_pipeline)",
    # The unified high-level façade of #3280: every `pinneapple/*.py` module is a re-export or a one-call
    # orchestrator over a backend that already has its node, so a node of the façade would be a second name for the
    # node of the call it forwards -- and the palette would then offer two ways to say the same step. One reason for
    # the package covers its modules (the reason of the nearest package above is the one a module inherits).
    "pinneapple": "the experimental unified façade (#3280): its `pinneapple/*.py` modules re-export or orchestrate "
                  "the backends that already have nodes (solve, data, train, pipeline), so a node here would be a "
                  "second name for the node of the call it forwards",
    "pinneapple_estimators": "the estimator contract of #1950-#1953 (the protocol, the scikit-learn and torch "
                             "adapters, the tabular estimator, the unit-aware feature pipeline): it is the type a "
                             "model that is not a field surrogate implements, and the step it enables -- a CSV, a "
                             "family and the target columns in, a fitted tabular model out -- is what "
                             "examples/estimator_thermal_surrogate runs end to end; no flow step composes it today",
    "pinneapple_intent.science": "the literature stage of text-to-science (#1862): it reads a claim from a source "
                                 "with the span it came from and reproduces it with a library call, which is a stage "
                                 "of intent.study's ladder rather than a step, and the numbers it reproduces come "
                                 "from the analyses that now have nodes of their own",
    "pinneapple_tools.reports": "the case study written from an evidence record (#1458) -- Problem, Approach, What "
                                "worked and what did not, Outcome, every number carrying the field it was read "
                                "from: it reads what a run already wrote, so it is the document rather than a "
                                "computation, and export.report writes the report of a flow from its nodes",
    "pinneapple_design.surrogate_inverse": "inverse design through a surrogate trained per case at start-up "
                                           "(seconds to minutes of MLP training); served by the apps/*_ai apps",
    "pinneapple_design.generative": "requirements in words to a built CAD part: the first step needs a language "
                                    "model and the rest needs the CadQuery kernel, and what it returns is a solid "
                                    "on disk with its gate -- the shape of `python -m` work rather than a step a "
                                    "flow form holds, and every number it reports is measured by the kernel",
    "pinneapple_design.design_gate": "the staged gate a generated design passes through (geometry, mesh, "
                                     "convergence, physics, objectives) and the record of which stage rejected it: it "
                                     "wraps the steps of a design campaign rather than computing one",
    "pinneapple_check": "the CI physics linter (runs on files in a repository, not in a flow)",
    # the parent is reached by the nodes pinneapple_flow/nodes/analysis_cards.py generates; the reason stays for
    # what those nodes hand over rather than compute: the registry, the result envelope and the wording (#1696)
    "pinneapple_core.analysis": "the analysis contract the generated analysis.<id> nodes hand over -- the registry, "
                                "the Result envelope (status, severity, sentence) and the two-language wording: a "
                                "flow step is the analysis, not the envelope it travels in",
    "pinneapple_lab": "covered by validate.lab (run, curation tiers, seal)",
    "pinneapple_autolab": "mission campaigns of a reference solver (hours of OpenFOAM runs with a budget); run by "
                          "examples/autolab_aero, not as one flow step",
    "pinneapple_llm": "LLM drafting: used by the LLM planner, problem.generic and twin.auto",
    "pinneapple_app": "a separate web application (not a library package)",
    "pinneapple_studio": "the Studio itself: it catalogs every library symbol as a tool and runs tools and examples "
                         "as jobs; a flow calls the tools it lists, not the catalog",
    "pinneapple_autolab.core": "the agent loop (toolbox, planners, execute) run inside autolab.* nodes",
    "pinneapple_intent.contract": "the StudyContract document itself -- the typed description of a study, its values "
                                  "and their provenance; intent.compile writes it and intent.study runs it",
    "pinneapple_intent.family": "the StudyFamily base class and its registry; a family is what intent.study runs, "
                               "and the registry is read when the sentence is compiled",
    "pinneapple_intent.families": "the installed families (heat wall, laminar pipe, cantilever beam), each reached "
                                 "through intent.study's ladder",
    "pinneapple_intent.cli": "the shell front end of the same calls (compile / run / replay), covered by "
                            "intent.compile and intent.study",
    "pinneapple_intent.field": "the field rung's machinery (the solver's solution exported as a bundle, the "
                               "equal-budget comparison of the candidates and the gates on each prediction); reached "
                               "through intent.study's surrogate rung when the contract asks for surrogate_kind "
                               "'field'",
    "pinneapple_reason.llm": "optional LLM advisor of the reasoning engine; flows reason without an LLM",
    "pinneapple_reason.narrative": "the text of Chain.explain, shown in the summary of reason.chain",
    "pinneapple_reason.props": "physical constants and properties read by the failure modes",
    "pinneapple_presets.cases": "the preset classes, run by preset.run / preset.validate",
    "pinneapple_presets.core": "the Preset base class behind preset.run",
    "pinneapple_presets.i18n": "the presets' English data sheet, read by the Studio and the Hub, not by a run",
    "pinneapple_presets.registry": "the catalogue preset.run chooses from (and the Hub index)",
    "pinneapple_presets.report": "writes the committed preset folders (python -m pinneapple_presets report)",
    "pinneapple_presets.surrogate": "the surrogate behind preset.run with fidelity = surrogate",
    "pinneapple_presets.viz3d": "3-D stills of the committed preset folders",
    "pinneapple_condense.benchmark": "the measured studies of the condensation report (subprocesses, up to an hour; "
                                     "run by examples/physics_condensation)",
    "pinneapple_condense.figures": "figures of the condensation report, drawn from the benchmark JSON",
    "pinneapple_condense.homogenize": "the Keff baseline, compared in the condensation benchmark",
    "pinneapple_condense.learned": "learned block operators (training is a campaign of block condensations); "
                                   "measured in the condensation benchmark",
    "pinneapple_condense.package": "the package description behind condense.package_thermal",
    "pinneapple_condense.substructure": "block condensation behind condense.package_thermal (via the hierarchy)",
    "pinneapple_condense.transient": "Craig-Bampton transient, measured in the condensation benchmark",
    "pinneapple_condense.meshless": "meshless (RBF-FD / GFDM) solution of the package, measured in the condensation "
                                    "benchmark (minutes per point cloud)",
    "pinneapple_condense.exceptions": "prior + exception patches, measured in the condensation benchmark",
    "pinneapple_condense.query": "the package query methods behind query.package",
    "pinneapple_condense.query_benchmark": "the measured query demo of the condensation report (minutes; run by "
                                           "examples/physics_condensation)",
    "pinneapple_query.core": "the query engine and planner behind query.package",
    "pinneapple_query.refs": "physical references parsed by query.package",
    "pinneapple_condense.algebraic": "algebraic condensation of any sparse operator, measured by the condensation "
                                     "falsification campaign (examples/condensation_falsification)",
    "pinneapple_condense.falsify": "the pre-registered falsification studies (subprocesses, minutes to an hour)",
    "pinneapple_condense.flow": "steady MAC-grid flow and heat assembler behind the CFD falsification tests",
    "pinneapple_condense.meshless2d": "2-D meshless discretisations of the CFD falsification tests",
    "pinneapple_analysis.dynamics": "dynamics toolkit (first-passage, Buckingham pi, Fisher, early warning, "
                                    "Koopman) used as a Python API; its flow nodes come with the toolkit's "
                                    "integration pull request",
    "pinneapple_physics.biology": "SBML import and biological ODE / excitable-media models, used through pinneapple_analysis.inverse_problems and examples/biology (a model library, not one flow step)",
    "pinneapple_simulation.granular": "a discrete element solver stepped in a python loop (thousands of steps per "
                                      "case): examples/granular_dem runs the mill, the wear calibration and the "
                                      "breakage test, and tests/test_granular_*.py check each layer",
    "pinneapple_simulation.hemodynamics": "Windkessel outlets and the Windkessel-coupled aorta OpenFOAM run (hours of pimpleFoam, examples/biology/aorta_windkessel.py), not a flow step",
    "pinneapple_data.cae.structural": "``StructuralRun`` -- one explicit-FEA run as a single object (frames sharing one "
                                      "connectivity, a time axis in seconds, named parts with their elements, a unit "
                                      "per field, provenance and the dropped/eroded/contact masks) and the four "
                                      "constructors that build it from a CrashResult, a legacy VTK series, a staged "
                                      "OpenRadioss case or an LS-DYNA ASCII run: it is the object the readers return "
                                      "and the trainers consume (a form cannot hold a run), introduced with #1500 "
                                      "and shown end to end by examples/structural_ingestion",
    "pinneapple_data.cae.training_set": "the normalisation between a run and a training set (deduplication, node "
                                        "decimation with the error it introduces, unit conversion, "
                                        "non-dimensionalisation and a split by geometry family), each step reported "
                                        "rather than done silently: it takes the StructuralRun objects of a campaign, "
                                        "not the scalars of a flow form -- examples/structural_ingestion runs it",
    "pinneapple_data.cae.lsdyna": "the open ASCII half of an LS-DYNA run (the keyword deck with its *PART, "
                                  "*SECTION_SHELL and *MAT sections, the nodout history, and the deck's own mesh): "
                                  "file readers for a solver's output, with the proprietary d3plot family "
                                  "deliberately out of scope (#1500), so they take a directory and a printed "
                                  "history rather than flow parameters",
    "pinneapple_data.cae.vtk_series": "the legacy-VTK time series the campaign writers leave behind (one file per "
                                      "instant, the ``anim_to_vtk`` layout): read_vtk_series/write_vtk_series are a "
                                      "file round trip over a StructuralRun, with no dependency on meshio, and the "
                                      "values they carry are checked by examples/structural_ingestion",
    "pinneapple_analysis.reproduction": "metrics and status rule of examples/paper_reproductions (offline "
                                        "scoring of committed seed results, not a flow step)",
    "pinneapple_analysis.report": "the one-page experiment report and its PDF (#919): every section is a view of "
                                   "something the repository already computes -- the manifest, the curation trust "
                                   "card, the quality checklist and the run's costs.json -- so it is the document a "
                                   "reviewer reads rather than a computation a node performs",
    "pinneapple_physics.paper_problems": "test problems of published papers (grids, references) read by "
                                         "examples/paper_reproductions runners, not a flow step",
    "pinneapple_physics.paper_problems_xtfc": "the X-TFC paper's problems, read by the "
                                              "examples/reproductions/xtfc_schiassi2021 runner, not a flow step",
    "pinneapple_physics.paper_problems_epi": "the compartmental models of the X-TFC parameter-discovery paper, read "
                                             "by the examples/reproductions/schiassi_epi2020 runner, not a flow step",
    "pinneapple_physics.fokasnets": "the FokasNets construction and its finite Global Relation (arXiv:2611.33549): "
                                    "the square assembly, its completion solve and the manufactured cases, read by "
                                    "the examples/reproductions/fokasnets_georgiou2026 runner and by "
                                    "tests/test_fokasnets.py. The training half lives in "
                                    "pinneapple_physics.fokasnets.neural, which needs torch",
    "pinneapple_science.report": "writes the committed examples/science folders, manifests and seals "
                                 "(python -m pinneapple_science report)",
    # Evidence, types and checks that cannot be a parameter form. The first four were already unreached on main when
    # the last two arrived (2026-11-22).
    "pinneapple_core.physics_tensor": "the tensor that knows its name, unit, domain and components (#186): it is the "
                                      "type the inputs and outputs of a node are, not a computation of its own",
    "pinneapple_core.catalog": "the read-only catalogue of #1478: it lists what the registry holds and reports where "
                               "the architecture views disagree; it is a query over other modules, not a step",
    "pinneapple_core.reproducibility": "the seed, the environment fingerprint and the twice-run check (#59): it is "
                                       "the evidence a run attaches, and its inputs are a callable and the process, "
                                       "which a flow form cannot hold",
    "pinneapple_data.provenance": "the minimum record a dataset, run or model must carry, and its validator (#39): "
                                  "evidence about a result, the role pinneapple_core.artifact also plays",
    "pinneapple_data.readiness": "the gate that composes schema, units, CAE quality, preflight and VeriPhysics to "
                                 "answer whether a dataset may start a training run (#1491): it runs before the "
                                 "node that trains, which reads its verdict",
    "pinneapple_data.review": "the engineering review record -- a named person approving a specific set of evidence "
                              "(#1493): a judgement and an audit trail, not a computation step",
    "pinneapple_data.factory": "the dataset factory of #2023/#2025 -- a design space with constraints and a seeded "
                              "sample, the solver capability matrix with its explainable ranking, and the versioned "
                              "manifest with the SHA-256 of every artefact: it is a command line "
                              "(`python -m pinneapple_data.factory plan`) that plans a campaign before any solver "
                              "runs, and the flow nodes it would take are the ones the campaigns already have",
    "pinneapple_data.registry": "one list of the public datasets and the pre-trained models with the licence, the "
                                "citation and the checksums, and the load of one of them (#528): what it returns is "
                                "the arrays a data node already takes (auto.data.datasets.*), and the choice -- which "
                                "dataset, under which licence -- is made before a flow is drawn and is written into "
                                "the run's record, not recomputed inside it",
    "pinneapple_analysis.decision": "decision-level surrogate validation (#1871): flip rate, ranking preservation, "
                                    "regret and the failure map take the truth and prediction arrays of a whole "
                                    "design sweep, which a flow form cannot hold (the reason "
                                    "pinneapple_data.multifidelity already has)",
    # The five modules the merges of 2026-11-24 brought in without a node and without a reason, which turned
    # tests/test_flow_library_nodes.py red on main for every frente. Each one is a shape a node cannot hold, and the
    # reason says which shape -- the debt that is left is the node, not the sentence.
    "pinneapple_analysis.design_study": "the study specification and run_study of #1036: it takes a whole study "
                                        "(objective, variables with bounds, a runner per point) and a folder, and "
                                        "the app's wizard (#31) is the caller -- a node of it would be the study "
                                        "itself, not a step inside one",
    "pinneapple_analysis.numerics": "the numerical lab of #1048/#1056-#1062: a catalogue of (problem, method) pairs "
                                    "with the order measured against step size and against cost, which the app reads "
                                    "as a table (#29); choosing a method happens before the run, not inside it",
    # The trust layer of #345. It is read, not run: both modules fill and hand over the record a prediction already
    # carries, so a node of them would be a second copy of the step that produced the prediction.
    "pinneapple_analysis.trust.record": "the Trust record itself (#345): the versioned object a prediction carries -- "
                                        "in_domain, horizon, residuals, measurement, uncertainty and provenance. It is "
                                        "a data shape, not a step; a node of it would be the prediction it describes",
    "pinneapple_analysis.trust.adapters": "the readers that fill that record from what the library already computes "
                                          "(the ensemble's residual lookahead, weather.evaluate's horizons, the "
                                          "uncertainty module, the decision verifiers). They run where the prediction "
                                          "is made, so a node here would duplicate that step and could disagree with it",
    "pinneapple_analysis.trust.producers": "the three producers of that one record (#345), driven by "
                                           "``scripts/trust_three_kinds.py``: they exist to show that the weather, the "
                                           "ensemble and the CFD surrogate end on the same adapter, and the JSON they "
                                           "emit is the artifact -- a node here would be a second copy of the step "
                                           "that made the prediction",
    "pinneapple_analysis.trust.forecast_skill": "the offline measurement behind the pre-trained experts' demo "
                                                "(#348): the ensemble against each of its models alone on the analytic "
                                                "advection truth, with the cost of each and the failure it names. It is "
                                                "a study its own script runs, not a step a flow composes",
    "pinneapple_analysis.posterior": "posterior sampling with the diagnostics that say whether the posterior is "
                                     "there: HMC and adaptive chains take a log-posterior callable and return chains "
                                     "plus R-hat and effective sample size, which is a study of its own; the node "
                                     "belongs with the inverse-problems one that owns the likelihood",
    "pinneapple_data.co_kriging": "the Kennedy-O'Hagan co-kriging of #103: it takes the arrays of two fidelity levels "
                                  "and returns a fitted surrogate with the discrepancy learned rather than assumed, "
                                  "which is the whole multi-fidelity study -- the sampling step is the one "
                                  "pinneapple_data.multifidelity already covers",
    "pinneapple_neural.physics_model": "the common PhysicsModel interface of #155: it is the type the five model "
                                       "families are, so a node uses it the way a node uses a dataclass, not as a "
                                       "computation of its own",
    "pinneapple_neural.problem_backends": "a problem trained on PyTorch, JAX or PhysicsNeMo (#75): the training "
                                          "itself is the 'pinn' method node (and pp.solve), which is what this "
                                          "backend calls; what it adds is the choice of engine, the artifact and "
                                          "the provenance, which the node already carries",
    "pinneapple_neural.residual_engines": "the MLP and its derivatives written once over two autodiff engines: a node "
                                          "runs a *method* (a residual, a loss, a step), and this is the leaf "
                                          "arithmetic those methods are made of -- choosing it is what "
                                          "pinneapple_neural.problem_backends already exposes as a parameter",
    "pinneapple_neural.backend_parity": "the check that two engines compute the same loss, gradients and field from "
                                        "one parameter tree: it produces a verdict about arithmetic, not a physics "
                                        "result, so it is a gate on the nodes rather than a node of its own",
    # The CalculiX run files, and the three modules the merges of 2026-11-25 put into api/core.json without a node:
    # what a verification reads *after* a solve, and what a study carries around one. A node is a step that produces
    # a result; these decide whether the result may be believed, and the solve itself is the node.
    "pinneapple_data.cae.ccx": "the files a CalculiX run leaves beside the deck -- the reaction totals and printed "
                               "displacements of the .dat, the increment summary of the .sta and the solver log, "
                               "with the verdict that classifies the run (#1508): a reader a verification compares "
                               "against, after the node that solves",
    "pinneapple_data.cae.xdmf": "the XDMF3 reader: an inline-XML mesh with its attributes into the same Mesh type "
                                "every other CAE reader returns, which is the input a solver node takes rather than "
                                "a step of its own",
    "pinneapple_analysis.trust.drift": "the drift baseline and monitor of a deployed model: it takes a window of "
                                       "inputs and predictions and returns whether the model still applies, with the "
                                       "retraining decision -- a judgement about a result, like the correction "
                                       "rules beside it",
    "pinneapple_analysis.trust.signed_report": "the signed trust report: it binds a report to the artifact and the "
                                               "residuals it was computed from and verifies the signature, which is "
                                               "the integrity of the evidence a node already produced",
    # Public modules introduced before release 1.0 that deliberately have no standalone Flow node.
    "pinneapple.lpm": (
        "campaign orchestration facade: the API coordinates solver, dataset, training and evidence "
        "stages; no standalone Flow node is registered for that facade"
    ),
    "pinneapple_analysis.spatial_sampling": (
        "guards the comparability of sampling protocols before evidence is compared; it consumes "
        "typed protocol records rather than standalone node inputs"
    ),
    "pinneapple_analysis.trust.benchmark": (
        "offline benchmark for measuring trust certificates across solver families; not an individual "
        "runtime certificate check"
    ),
    "pinneapple_analysis.trust.geometry_similarity": (
        "geometry descriptors and a fitted similarity model support applicability assessment; no "
        "typed Flow contract for the fitted reference set"
    ),
    "pinneapple_analysis.validation.fault_injection.screening": (
        "defensive dataset integrity screening requires a governed reference dataset and screening "
        "records; not exposed as a general-purpose Flow operation"
    ),
    "pinneapple_analysis.validation.fault_injection.screening_bench": (
        "offline evaluation of defensive dataset screening; not an operation exposed in a Flow graph"
    ),
    "pinneapple_analysis.validation.mesh_adequacy": (
        "postprocessing assessment of mesh refinement evidence; not a mesh generator or an "
        "independent solver operation"
    ),
    "pinneapple_core.native": (
        "discovery and diagnostics for the compiled execution backend selected by the Python runtime; "
        "not a physics task"
    ),
    "pinneapple_data.aerozoo": (
        "AeroZoo dataset adapter and sample utilities; no dedicated Flow input contract for its "
        "dataset records"
    ),
    "pinneapple_data.audit_admission": (
        "admission-policy adapter for a pre-existing audit card; it does not verify the dataset bytes "
        "or perform an audit"
    ),
    "pinneapple_data.procedural": (
        "on-demand PDE benchmark datasets and rollout scoring; no standalone Flow adapter for the "
        "generated dataset contract"
    ),
    "pinneapple_neural.architectures.rom.physics_residual": (
        "physics-informed reduced model fit requires training snapshots and residual configuration; "
        "no dedicated Flow node for that training contract"
    ),
    "pinneapple_neural.case_surrogate": (
        "whole dataset-to-surrogate study over a directory of cases; not one isolated Flow task"
    ),
    "pinneapple_neural.trainer.scipy_lbfgsb": (
        "trainer primitive consumes live PyTorch parameters and a Python loss callback; neither is a "
        "Flow form value"
    ),
    "pinneapple_neural.trainer.surrogate_fabric": (
        "a table-fitting pipeline (fit every candidate family on one seeded split, score, choose one per target, "
        "store the interval and the validity envelope); run from the apps and the command line, not a single form call"
    ),
    "pinneapple_physics.axisymmetric": (
        "axisymmetric residuals operate on a differentiable model and coordinates, as training "
        "components rather than a standalone solve"
    ),
    "pinneapple_physics.closed_form.crush": (
        "the Abramowicz-Jones closed-form reference (mean crushing force and the curve around it), consumed by the "
        "crash-surrogate example and the crash studies rather than by a node of its own"
    ),
    "pinneapple_physics.closed_form.analyses": (
        "the declarations of the analyses the library ships; each one is a node of its own, generated from its card "
        "by pinneapple_flow/nodes/analysis_cards.py (analysis.<id>, #1696), so this module is where they are "
        "declared rather than a step"
    ),
    "pinneapple_physics.engineering_trace": (
        "requirement and evidence records carry engineering provenance; they are data contracts "
        "rather than computation nodes"
    ),
    "pinneapple_physics.engineering_verification": (
        "records an existing check result against a requirement; it neither runs the solver nor "
        "verifies physics independently"
    ),
    "pinneapple_physics.paper_problems_raissi": (
        "reference grids and fields for reproducing a published PINN benchmark; not a distinct Flow "
        "operation"
    ),
    "pinneapple_physics.pipe_pressure_reference": (
        "bounded straight-pipe correlation used as verification evidence; no standalone Flow "
        "registration for this reference case"
    ),
    "pinneapple_physics.validation": (
        "namespace for numerical validation helpers that support independent checks; the package "
        "itself exposes no separate Flow operation"
    ),
    "pinneapple_simulation.fmi": (
        "FMU export and archive assembly require an export target and packaging environment; distinct "
        "from Flow's simulation of an existing FMU"
    ),
    "pinneapple_simulation.julia": (
        "runtime bridge starts and configures the Julia backend for solver integrations; not a "
        "standalone engineering operation"
    ),
    "pinneapple_simulation.meshing": (
        "OpenFOAM mesh lifecycle requires an existing case and solver-side file orchestration; no "
        "standalone Flow contract for those artifacts"
    ),
    "pinneapple_simulation.oilfield": (
        "illustrative oilfield simulation and monitoring study has no dedicated Flow data contract"
    ),
    "pinneapple_simulation.orbital_benchmark": (
        "standalone cross-backend benchmark for an independent orbital reference; not part of the "
        "Flow validation catalog"
    ),
    "pinneapple_simulation.orbital_external": (
        "optional external-backend adapter delegated by its Python caller; not a registered Flow "
        "operation"
    ),
    "pinneapple_simulation.orbital_intent": (
        "orbital reference solver and backend interface have no dedicated typed Flow contract"
    ),
    "pinneapple_systems.wind": (
        "wind-farm engineering vertical combines SCADA, power-curve and wake models; no dedicated "
        "Flow contract for the coupled study"
    ),
}


def packages() -> list[str]:
    return sorted(p.name for p in source_root(ROOT).iterdir() if p.is_dir() and p.name.startswith("pinneapple")
                  and (p / "__init__.py").is_file())


def modules(pkg: str) -> list[str]:
    """Every module under ``pkg``, at **any** depth: the walk descends into sub-packages (a directory with an
    ``__init__.py``) and skips the names that start with ``_``. ``pkgutil.walk_packages`` would do the same but
    imports what it visits, and this runs on every coverage read (#1883: the one-level version left
    ``pinneapple_physics.pinn_solver.compiler.integral_kinds`` out of both the table and the node catalog)."""
    out: list[str] = []

    def walk(path: Path, prefix: str) -> None:
        for m in pkgutil.iter_modules([str(path)]):
            if m.name.startswith("_"):
                continue
            full = f"{prefix}.{m.name}"
            out.append(full)
            if m.ispkg:
                walk(path / m.name, full)

    walk(source_root(ROOT) / pkg, pkg)
    return sorted(out)


def core_modules() -> set[str]:
    """The modules the frozen core API lists (``api/core.json``, kept current by
    ``python -m pinneapple_stability.api --write`` and reviewed in every pull request that touches the public API):
    whatever sits at any depth, these are the modules whose shape is a promise, so the gate follows them down."""
    try:
        data = json.loads(CORE_SNAPSHOT.read_text())
    except (OSError, ValueError):                     # a checkout without the snapshot owes nothing from it
        return set()
    return set(data.get("modules") or {})


def owing(module: str, core: set[str] | None = None) -> bool:
    """Whether ``module`` must have a node or a stated reason: every first-level row (the packages and their modules,
    what the gate has always asked) and every module the core API lists, however deep."""
    return module.count(".") <= 1 or module in (core_modules() if core is None else core)


_MOD = re.compile(r"\bpp\.[a-z_]+|\bpinneapple[a-z_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")


def node_targets(auto: bool = True) -> dict[str, set[str]]:
    """module path -> node types that call into it (``auto``: with the nodes generated from the public API)."""
    from .registry import REGISTRY
    out: dict[str, set[str]] = {}
    pp = {"pp.solve": "pinneapple_physics.solving", "pp.trust_card": "pinneapple_analysis.trust",
          "pp.sobol_indices": "pinneapple_analysis.sensitivity", "pp.viz": "pinneapple_tools.visualization"}
    for s in REGISTRY.specs():
        if s.type.startswith("custom.") or (not auto and s.type.startswith("auto.")):
            continue                              # user-defined types reuse allowlisted calls; not library coverage
        for m in _MOD.findall(s.calls or ""):
            if m.startswith("pp."):
                out.setdefault("pinneapple", set()).add(s.type)       # the pp namespace itself
            m = pp.get(m, m)
            out.setdefault(m, set()).add(s.type)
    return out


def _stated_reason(module: str, reasons: dict[str, str]) -> str:
    """The reason recorded for ``module``: its own, or the one of the nearest package above it (a module deep inside
    a package that already says why the family has no node is not unreached on its own)."""
    parts = module.split(".")
    for i in range(len(parts), 0, -1):
        reason = reasons.get(".".join(parts[:i]))
        if reason:
            return reason
    return ""


def coverage(auto: bool = True) -> list[dict[str, str | bool]]:
    """One row per package and per module, at any depth: the node types that reach it, or why there are none (a
    curated reason, or the one the public-API scan of :mod:`pinneapple_flow.autocalls` recorded), and whether the
    row owes one (:func:`owing`)."""
    targets = node_targets(auto)
    reasons = dict(REASONS)
    if auto:
        from .autocalls import load
        reasons.update(load()["reasons"])
    core = core_modules()
    rows: list[dict[str, str | bool]] = []
    for pkg in packages():
        mods = modules(pkg) or [pkg]
        for m in [pkg] + [x for x in mods if x != pkg]:
            nodes = sorted({t for k, v in targets.items() for t in v if k == m or k.startswith(m + ".")})
            rows.append({"module": m, "nodes": ", ".join(nodes),
                         "reason": "" if nodes else _stated_reason(m, reasons), "owing": owing(m, core)})
    return rows


def counts(rows: list[dict[str, str | bool]] | None = None) -> dict[str, int]:
    """The numbers of the table: ``unreached`` counts the rows that owe a node or a reason and have neither (what the
    gate and the command fail on); ``internal`` the deeper rows that owe nothing and have neither, which the node
    catalog does not need to answer for."""
    rows = coverage() if rows is None else rows
    missing = [r for r in rows if not r["nodes"] and not r["reason"]]
    return {"modules": len(rows), "with_nodes": sum(1 for r in rows if r["nodes"]),
            "with_reason": sum(1 for r in rows if not r["nodes"] and r["reason"]),
            "unreached": sum(1 for r in missing if r["owing"]),
            "internal": sum(1 for r in missing if not r["owing"])}


def markdown() -> str:
    rows = coverage()
    c = counts(rows)
    from .autocalls import load
    auto = load()["calls"]
    ok = sum(a.get("check", "").startswith("runs") for a in auto)
    out = ["# Flow Studio coverage of the library", "",
           f"**{c['modules']} packages / modules: {c['with_nodes']} with nodes, {c['with_reason']} with a stated "
           f"reason, {c['unreached']} unreached.** The walk reaches every module at any depth; `internal` in the rows "
           f"below marks the {c['internal']} deeper modules that owe no row of their own (no first-level gate, no "
           "entry in `api/core.json`), so a module that introduces a capability four levels down still appears here.",
           "",
           "Generated by `python -m pinneapple_flow coverage` from the node registry (each node declares the library "
           "calls it wraps), the curated reasons in `pinneapple_flow/coverage.py` and the public-API scan of "
           "`pinneapple_flow/autocalls.py` (`python -m pinneapple_flow autocalls`). Curated nodes come first in each "
           f"row; `auto.*` nodes are generated from type-hinted public functions ({len(auto)} nodes, {ok} of them run "
           "with their default form values, the rest need input: each node shows its check). A module without a node "
           "says why: a curated reason, or what the scan found (only classes, or functions that take objects, files "
           "or code). `tests/test_flow_library_nodes.py` fails when a first-level module, or a module the core API "
           "lists at any depth, is neither.", "",
           "| package / module | node types | why not a node |", "|---|---|---|"]
    for r in rows:
        nodes = str(r["nodes"]).split(", ") if r["nodes"] else []
        cur = [n for n in nodes if not n.startswith("auto.")]
        au = [n for n in nodes if n.startswith("auto.")]
        cell = ", ".join(cur + ([f"{len(au)} auto (" + ", ".join(a.rsplit(".", 1)[1] for a in au[:6])
                                 + (", ..." if len(au) > 6 else "") + ")"] if au else []))
        why = str(r["reason"]) or ("" if r["owing"] else "internal: reached through the package above")
        out.append(f"| `{r['module']}` | {cell} | {why} |")
    return "\n".join(out) + "\n"
