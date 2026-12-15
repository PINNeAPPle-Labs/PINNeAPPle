"""pinneapple_worldmodel — Generalist Physics AI World Model.

Builds a *Physics Foundation Model* — a generalist AI trained across many
physics domains — using all simulation, validation, meta-learning, and
modelling tools available in Pinneapple.

What is a Physics Foundation Model?
------------------------------------
A model that learns to predict physical system evolution::

    f_θ(state_t, descriptor) → state_{t+1}

where ``state_t`` is a spatial field (temperature, velocity, pressure, …) and
``descriptor`` encodes the PDE parameters, domain shape, and physics context.
Trained across many physics domains, the model builds a general prior over
physical system dynamics — a foundation model for physics AI.

Pipeline overview
-----------------
::

    PhysicsAIPipeline
    │
    ├─ Stage 1 — Multi-source dataset generation
    │     PhysicsDatasetFactory
    │       ├─ solver  → pinneapple_solvers (FDM / LBM / FEM / SPH)
    │       ├─ pinn    → pinneapple_pinn (PINN residual data)
    │       ├─ symbolic→ pinneapple_symbolic (analytical solutions)
    │       └─ colloc  → pinneapple_data (collocation sampling)
    │     DatasetCatalog (organised by scenario + source)
    │
    ├─ Stage 2 — Specialist training
    │     SpecialistTrainer
    │       ├─ pinneapple_train  (AdamW, AMP, cosine LR)
    │       ├─ pinneapple_validate (conservation checks)
    │       ├─ pinneapple_uq     (aleatoric + epistemic UQ)
    │       └─ pinneapple_transfer (domain adaptation)
    │     ModelZoo (one specialist per scenario)
    │
    ├─ Stage 3 — Meta-learning
    │     MetaLearner (MAML / Reptile, or pinneapple_meta)
    │     → meta-initialised PhysicsWorldModel
    │
    ├─ Stage 4 — Foundation model assembly
    │     WaMaModel (weight-averaged soup of specialists)
    │     PhysicsFoundationModel (FNO + cross-attention + LoRA adapters)
    │     Fine-tuned on merged multi-source catalog
    │
    └─ Stage 5 — Benchmark evaluation
          PhysicsBenchmark (6 standard tasks, conservation checks)

Secondary pipeline — solve any physics problem
-----------------------------------------------
::

    PhysicsOrchestrator + ProblemStatement

Treats every Pinneapple capability as a callable tool and chains them
automatically to solve forward / inverse / design / discovery /
forecast / digital-twin / uncertainty problems.

Quick start
-----------
::

    from pinneapple_worldmodel import PhysicsAIPipeline, PhysicsAIConfig

    pipeline = PhysicsAIPipeline(PhysicsAIConfig(
        scenarios=["heat_2d", "burgers_1d", "advection_2d", "ns2d_cavity"],
        sources=["solver", "pinn"],
        n_samples=500,
        device="cuda",
        save_dir="./physics_ai_output",
    ))
    result = pipeline.run()
    mega_model = result.mega_model
    zoo        = result.zoo

Orchestrator quick start
------------------------
::

    from pinneapple_worldmodel import PhysicsOrchestrator, ProblemStatement

    # Solve an inverse problem
    result = PhysicsOrchestrator().solve(ProblemStatement(
        kind="inverse",
        pde_hint="burgers_1d",
        observations=my_data,
        output=["params_estimate", "uncertainty"],
    ))

    # Discover governing equations from data
    result = PhysicsOrchestrator().solve(ProblemStatement(
        kind="discovery",
        observations=trajectory_data,
        output=["equations"],
    ))

Custom scenario
---------------
::

    from pinneapple_worldmodel import PhysicsScenario, DatasetBuilder, DatasetConfig

    my_scenario = PhysicsScenario(
        name="my_ns",
        pde_kind="ns2d",
        grid_shape=(128, 128),
        t_span=(0.0, 10.0),
        n_steps=100,
        param_ranges={"Re": (200.0, 2000.0)},
        bc_type="dirichlet_zero",
    )
    dataset = DatasetBuilder(DatasetConfig(
        scenarios=[my_scenario],
        n_samples_per_scenario=300,
    )).build()

Tool registry
-------------
::

    from pinneapple_worldmodel import PhysicsToolRegistry

    reg = PhysicsToolRegistry()
    reg.register_all()
    print(reg.summary())
    tool = reg.get("simulate_trajectory")
    traj = tool.call(scenario="heat_2d", n_steps=50)
"""
from __future__ import annotations

# --- Benchmark ---
from .benchmark import (
    BUILTIN_TASKS,
    BenchmarkResult,
    BenchmarkTask,
    PhysicsBenchmark,
)
from .camera_system import (
    CameraConfig,
    CameraSystem,
    MultiCameraArray,
)

# --- Curriculum (legacy) ---
from .curriculum import CurriculumConfig, CurriculumStage, PhysicsCurriculum

# --- Dataset ---
from .dataset import DatasetBuilder, DatasetConfig, WorldModelDataset

# --- Multi-source dataset factory ---
from .dataset_factory import (
    DatasetCatalog,
    DatasetEntry,
    FactoryConfig,
    PhysicsDatasetFactory,
)
from .dataset_packager import (
    DatasetManifest,
    DatasetPackager,
    PackagedSample,
    PackagerConfig,
)
from .generate_datasets import (
    generate as generate_datasets,
)
from .generate_datasets import (
    generate_via_factory,
    load_catalog,
)

# --- Geometry ---
from .geometry import (
    BUILTIN_DOMAINS,
    BoundaryRegion,
    Box3D,
    Circle,
    Difference,
    GeometryBase,
    Intersection,
    PhysicsDomain,
    Polygon,
    Rectangle,
    Sphere,
    Union,
    make_annulus,
    make_cavity,
    make_channel,
    make_channel_with_cylinder,
    make_l_shaped,
    make_unit_square,
)

# --- Foundation model ---
from .mega_model import (
    FoundationConfig,
    LoRALinear,
    PhysicsDescriptorEncoder,
    PhysicsFoundationModel,
)

# --- Meta-learning ---
from .meta_learning import MetaConfig, MetaLearner, TaskDistribution

# --- World model (FNO-based) ---
from .model import PhysicsWorldModel, WorldModelConfig

# --- Model zoo ---
from .model_zoo import EnsembleModel, ModelZoo, WaMaModel, ZooEntry

# --- Orchestrator ---
from .orchestrator import OrchestratorResult, PhysicsOrchestrator, ProblemStatement
from .photorealistic_enhancer import (
    EnhancerConfig,
    PhotorealisticEnhancer,
    register_enhancer,
)
from .physics_renderer import PhysicsRenderer, RendererConfig, RenderResult

# Stages 2 & 3 — Physics Solver Bridge + Ground Truth Packager
from .physics_solver_bridge import (
    GroundTruthPackager,
    PhysicsSolverBridge,
    SolverBridgeConfig,
    SolverOutput,
)

# --- Tool registry ---
from .physics_tools import PhysicsTool, PhysicsToolRegistry

# --- Pipeline ---
from .pipeline import PhysicsAIConfig, PhysicsAIPipeline, PhysicsAIPipelineResult

# Legacy pipeline (kept for backwards compatibility)
from .pipeline import PhysicsAIPipeline as WorldModelPipeline  # noqa: F401
from .reality_randomizer import RandomizerConfig, RealityRandomizer

# --- Core scenario & simulation ---
from .scenario import BUILTIN_SCENARIOS, PhysicsScenario

# ── Physics Synthetic Data Factory (9-stage pipeline) ──────────────────────
from .scenario_generator import ScenarioGenerator, ScenarioSpec
from .simulator import PhysicsSimulator, TrajectoryData

# --- Specialist trainer ---
from .specialist_trainer import SpecialistConfig, SpecialistTrainer
from .synthetic_factory import (
    FactoryResult,
    SyntheticDataFactory,
    SyntheticFactoryConfig,
    generate_chemical_mixing,
    generate_cylinder_flow,
    generate_heat_transfer,
    generate_pipe_flow,
)

# --- Training & dataset generation entry points ---
from .train import (
    run_pipeline,
    train_foundation,
    train_meta,
    train_specialist,
)

# --- Trainer ---
from .trainer import WorldModelLoss, WorldModelTrainConfig, WorldModelTrainer
from .training_hooks import (
    CosmosEncoderDataset,
    InversePINNDataset,
    NeuralOperatorDataset,
    PhysicsAIDataset,
    PhysicsDecoderDataset,
    TrainingHooks,
)

__all__ = [
    # Scenario
    "PhysicsScenario",
    "BUILTIN_SCENARIOS",
    # Simulation
    "PhysicsSimulator",
    "TrajectoryData",
    # Dataset
    "WorldModelDataset",
    "DatasetBuilder",
    "DatasetConfig",
    # Dataset factory
    "PhysicsDatasetFactory",
    "FactoryConfig",
    "DatasetCatalog",
    "DatasetEntry",
    # Geometry
    "GeometryBase",
    "Rectangle",
    "Circle",
    "Polygon",
    "Box3D",
    "Sphere",
    "Union",
    "Intersection",
    "Difference",
    "BoundaryRegion",
    "PhysicsDomain",
    "make_unit_square",
    "make_cavity",
    "make_channel",
    "make_channel_with_cylinder",
    "make_l_shaped",
    "make_annulus",
    "BUILTIN_DOMAINS",
    # World model
    "PhysicsWorldModel",
    "WorldModelConfig",
    # Trainer
    "WorldModelTrainer",
    "WorldModelTrainConfig",
    "WorldModelLoss",
    # Curriculum
    "PhysicsCurriculum",
    "CurriculumConfig",
    "CurriculumStage",
    # Model zoo
    "ModelZoo",
    "ZooEntry",
    "EnsembleModel",
    "WaMaModel",
    # Specialist trainer
    "SpecialistTrainer",
    "SpecialistConfig",
    # Meta-learning
    "MetaLearner",
    "MetaConfig",
    "TaskDistribution",
    # Foundation model
    "PhysicsFoundationModel",
    "FoundationConfig",
    "LoRALinear",
    "PhysicsDescriptorEncoder",
    # Benchmark
    "PhysicsBenchmark",
    "BenchmarkTask",
    "BenchmarkResult",
    "BUILTIN_TASKS",
    # Tool registry
    "PhysicsToolRegistry",
    "PhysicsTool",
    # Orchestrator
    "PhysicsOrchestrator",
    "ProblemStatement",
    "OrchestratorResult",
    # Pipeline
    "PhysicsAIPipeline",
    "PhysicsAIConfig",
    "PhysicsAIPipelineResult",
    # Training entry points
    "train_specialist",
    "train_meta",
    "train_foundation",
    "run_pipeline",
    # Dataset generation entry points
    "generate_datasets",
    "generate_via_factory",
    "load_catalog",
    # ── Physics Synthetic Data Factory ─────────────────────────────────────
    # Stage 1 — Scenario generator
    "ScenarioGenerator",
    "ScenarioSpec",
    # Stage 4 — Physics renderer
    "PhysicsRenderer",
    "RendererConfig",
    "RenderResult",
    # Stage 5 — Camera system
    "CameraConfig",
    "MultiCameraArray",
    "CameraSystem",
    # Stage 6 — Reality randomizer
    "RealityRandomizer",
    "RandomizerConfig",
    # Stage 7 — Photorealistic enhancer
    "PhotorealisticEnhancer",
    "EnhancerConfig",
    "register_enhancer",
    # Stage 8 — Dataset packager
    "DatasetPackager",
    "PackagerConfig",
    "PackagedSample",
    "DatasetManifest",
    # Stage 9 — Training hooks
    "PhysicsAIDataset",
    "CosmosEncoderDataset",
    "PhysicsDecoderDataset",
    "InversePINNDataset",
    "NeuralOperatorDataset",
    "TrainingHooks",
    # Stages 2 & 3 — solver bridge + ground truth packager
    "SolverOutput",
    "SolverBridgeConfig",
    "PhysicsSolverBridge",
    "GroundTruthPackager",
    # Main orchestrator
    "SyntheticFactoryConfig",
    "SyntheticDataFactory",
    "FactoryResult",
    # Convenience one-liners
    "generate_pipe_flow",
    "generate_cylinder_flow",
    "generate_heat_transfer",
    "generate_chemical_mixing",
]

# experimental (labs): see pinneapple_stability and docs/api_stability.md; nothing here changes behaviour
from pinneapple_stability import warn_experimental as _warn_experimental  # noqa: E402

_warn_experimental(__name__)
