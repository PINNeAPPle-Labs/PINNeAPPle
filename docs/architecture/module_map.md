# Module map

The library, as nine folders. Each holds several modules, so the tree says what belongs with what before it says how
many packages there are. This file is the canonical copy of the map; the README shows the same tree on its front
page, and `tests/test_module_map.py` fails when the two drift apart.

```
PINNeAPPle
│
├── Problems and physics
│   ├── pinneapple_core            Field, Mesh, Domain, Geometry: shared primitives
│   ├── pinneapple_physics         PDE specs and presets, PINN compiler, SymPy → autograd, closed forms, adaptive
│   │                              ensembles, physics audit (assumptions, routing, failure attribution), ERA5
│   │                              weather forecasting, accretion and GR ray tracing
│   ├── pinneapple_presets         industrial problems already set up, solved and validated
│   ├── pinneapple_problemdesign   plain-language problem → PDE spec (elicitation, knowledge base, codegen)
│   ├── pinneapple_science         experiments by area of science, at research level
│   ├── pinneapple_condense        adaptive physics condensation: a reduced model that keeps the physics
│   └── pinneapple_query           a physical quantity at a stable reference, under conditions, to an accuracy
│
├── Models and training
│   ├── pinneapple_neural          SIREN, FNO, DeepONet, AFNO, MeshGraphNet, transformers, recurrent, reservoir,
│   │                              ROMs; trainers (DDP, causal, two-phase); predictors; operator-framework bridge
│   ├── pinneapple_adaptation      transfer learning and meta-learning (MAML, Reptile) across PDE families
│   ├── pinneapple_estimators      one contract for every model that is not a field surrogate
│   ├── pinneapple_quantum         variational quantum circuits with PDE losses (VQ-PINN), simulators, hardware
│   └── pinneapple_worldmodel      a physics foundation model trained across domains, and its data factory
│
├── Simulation and design
│   ├── pinneapple_simulation      FEM, FDM, FVM, spectral, SPH, LBM, MPM; OpenFOAM, FEniCS, CalculiX, FMU bridges
│   ├── pinneapple_systems         time series, co-simulation graphs, digital twins (EKF/EnKF), process components
│   ├── pinneapple_design          SDF/CSG geometry, aero (VLM, airliner), thermal (heat sinks), qualitative
│   │                              preview, adjoint, Bayesian and evolutionary optimisation
│   └── pinneapple_industrial      engineering models and decision acceleration on the library's own solvers
│
├── Trust, verification and decisions
│   ├── pinneapple_analysis        uncertainty, validation, verification, inverse problems, data assimilation,
│   │                              state estimation, trust and cost
│   ├── pinneapple_veriphysics     Decision Record, evidence report, applicability map, robustness, recommendation,
│   │                              physics-residual detection of manipulated sensor data
│   ├── pinneapple_check           a physics linter for CI
│   ├── pinneapple_decision        probabilistic decision layer: which experiment next, under hard constraints,
│   │                              learning only from verified results
│   ├── pinneapple_reason          the chain of whys of an engineering design, computed
│   └── pinneapple_security        manifests, signatures, provenance (in-toto/SLSA), SBOM, audit trail, privacy
│
├── Data and knowledge
│   ├── pinneapple_data            datasets, CAE mesh and field I/O, simulation metadata, preflight, lineage
│   ├── pinneapple_perception      physics from images, video and audio (PIV, geometry, modal frequencies)
│   ├── pinneapple_pdb             physics database: templates, shards, derived quantities, benchmarks
│   ├── pinneapple_catalog         what the library knows about, with sources
│   └── pinneapple_atlas           public scientific knowledge, and how much of it the library covers
│
├── Visualisation and apps
│   ├── pinneapple_twin3d          3D digital twins in the browser (glTF/USD), OpenFOAM scenes, scans
│   ├── pinneapple_blender         fields and trajectories to Blender, Cycles renders
│   ├── pinneapple_tools           plots, model export (ONNX, TorchScript), HPO, benchmark suite, sandboxes
│   ├── pinneapple_app             web app for benchmarking models on physics problems
│   └── pinneapple_studio          the Studio: HTTP API and CLI over the same catalogue
│
├── Ways in: words, agents and speculative studies
│   ├── pinneapple_mcp             the library as an MCP server: solve, benchmark and validate from any agent
│   ├── pinneapple_llm             LLM-drafted pipelines gated by a physics guardrail
│   ├── pinneapple_advisor         a problem in words in, a study pipeline out, as a process diagram
│   ├── pinneapple_intent          a sentence in, a verified and replayable physics study out
│   └── pinneapple_futures         speculative physics and engineering studies
│
├── Running and operating
│   ├── pinneapple_lab             experiment runner and database: runs, checks, code, datasets, HTML catalogue
│   ├── pinneapple_arena           YAML-driven multi-model benchmarks (80+ architectures)
│   ├── pinneapple_autolab         the autonomous lab: an agent that manages evidence to make decisions
│   ├── pinneapple_orchestration   Prefect pipelines
│   ├── pinneapple_flow            engineering flows as typed node graphs, planned from a description
│   ├── pinneapple_pipeline        the surrogate-model pipeline behind `pp.surrogate`
│   └── pinneapple_plugins         third-party solvers, models, benchmarks and adapters, registered from outside
│
└── Platform and distribution
    ├── pinneapple_registry        self-hosted model and dataset registry, experiment tracking
    ├── pinneapple_hub             push_to_hub / from_pretrained with model cards
    ├── pinneapple_stability       what is stable, what is experimental, and what that promises
    └── pinneapple_integrations    backends from other tools
```

## What the folders are, and what they are not

They are the map, not the disk. The packages still live side by side at the repository root — merging them physically
is the second step of [the package surface proposal](package_surface_proposal.md), because 400-odd import sites depend
on the names as they are, and the front door ([`pp.__all__`](public_namespace.md), 45 names) already carries the
organisation a reader meets first. Moving files would rename import paths for everybody; drawing the folders costs
nothing and can be undone.

Two rows are directories rather than importable modules: `pinneapple_app` (the app's Dockerfiles and backend) and
`pinneapple_integrations` (one package per integrated tool). They are in the map because they are in the repository.

Three rules the map keeps:

1. **No folder of one.** A folder that holds a single module is a heading pretending to be a category; the module goes
   where its neighbours are (`pinneapple_stability` sits with the platform modules, `pinneapple_condense` with the
   physics ones).
2. **Every module appears once.** The 48 real packages are each in exactly one folder. `pinneapple_models`,
   `pinneapple_solvers` and `pinneapple_train` are compatibility aliases of modules that are listed, so they are
   stated below the tree instead of drawn as peers.
3. **The folder is named for what the module does, not for the technology inside it.** `pinneapple_veriphysics` is in
   *Trust, verification and decisions*, not in *Models*, because what it produces is a decision about a model rather
   than a model.

## Reaching a module

Every folder's modules are importable exactly as named (`from pinneapple_simulation import ...`) and reachable from
the top-level package as `pp.<alias>`, with `pp.advanced.<alias>` the same object:

```python
import pinneapple as pp

pp.advanced.simulation is pp.simulation     # True: one namespace, two ways in
pp.advanced.veriphysics                     # the module, from the folder called Trust
sorted(pp.advanced.namespaces())[:5]        # the 99 aliases the facade forwards
```
