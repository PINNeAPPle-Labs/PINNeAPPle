"""
pinneapple — Physics-Informed Neural Networks for Engineering and Research.

A unified library for building, training, and deploying physics-informed
surrogate models and digital twins at research and industrial scale.

Quick start
-----------
>>> import pinneapple as pp

>>> # List all available problem presets
>>> pp.list_presets()

>>> # Load a problem
>>> spec = pp.get_preset("burgers_1d", nu=0.01)

>>> # Check available models (registry names are lowercase, e.g. "vanilla_pinn")
>>> pp.list_models()

>>> # Build a model (see examples/ for full training workflows)
>>> model = pp.build_model("vanilla_pinn", in_dim=2, out_dim=1)

>>> # Create a digital twin
>>> dt = pp.build_digital_twin(model, field_names=["u"])

>>> # Print a summary of a preset and suggested next steps
>>> pp.quickstart("burgers_1d")

Submodules
----------
This top-level package eagerly re-exports selected functions/classes from
the packages below (see the ``try/except`` import blocks further down this
file for the exact symbols). Import from the underlying package directly
for anything not re-exported here.

- pinneapple_physics     problem presets/PDE specs (pde_environment), the
                        symbolic PDE compiler and BC enforcement
                        (symbolic_pde: SymbolicPDE, HardBC, PeriodicBC, ...),
                        and the physics-loss compiler plus DoMINO domain
                        decomposition (pinn_solver)
- pinneapple_neural      model architectures and registry (architectures:
                        SIREN, ModifiedMLP, HashGridMLP, MeshGraphNet, AFNO,
                        ModelRegistry), training (trainer: Trainer,
                        TrainConfig, TwoPhaseTrainer, TimeMarchingTrainer,
                        DDPPINNTrainer, CausalPINNTrainer), and inference /
                        post-processing (predictor: infer_on_grid_1d/2d,
                        FlowVisualizer, streamlines, isosurfaces)
- pinneapple_data        collocation sampling (CollocationSampler) and
                        residual-based active learning
- pinneapple_design      geometry primitives and CSG domains (geometry) and
                        design optimization (design_optimizer: DesignOptLoop,
                        objectives, constraints, adjoint shape optimization)
- pinneapple_analysis    uncertainty quantification (uncertainty), physical
                        consistency validation (validation), and inverse
                        problems (inverse_problems: EKI, sensitivity, misfits)
- pinneapple_systems     digital twin runtime (digital_twin)
- pinneapple_simulation  differentiable particle/rigid-body/MPM dynamics
                        (particle_dynamics) and mesh/FDM/FEM/FVM CFD solvers
                        including the CAD→mesh→NS pipeline (numerical_solvers)
- pinneapple_tools       model export to ONNX/TorchScript (model_export),
                        multi-backend PyTorch+JAX support (compute_backends),
                        and the benchmark suite including transfer- and
                        meta-learning benchmarks (benchmark_suite)
- pinneapple_worldmodel  world foundation model integration (Cosmos adapter)

A few of these are also available as separate top-level packages that are
pure compatibility shims re-exporting the same symbols: pinneapple_models
(→ pinneapple_neural.architectures), pinneapple_train (→
pinneapple_neural.trainer), pinneapple_solvers (→
pinneapple_simulation.numerical_solvers). ``pinneapple_arena`` (YAML/JSON
multi-model benchmark runner) and ``pinneapple_quantum`` (hybrid
classical–quantum ML) are independent top-level packages, not re-exported
here.

Several of the names above are also reachable lazily as
``pinneapple.<name>``, e.g. ``pp.models``, ``pp.train``, ``pp.solvers``,
``pp.data``, ``pp.arena``, ``pp.quantum``, ``pp.worldmodel``.

The decision layer (``pinneapple_decision``: which experiment to run next,
never the physical result) is reachable lazily as ``pp.decide``,
``pp.execute``, ``pp.verify``, ``pp.run_tree`` and ``pp.decision_engine``;
the first access imports it, ``import pinneapple`` does not.

Examples
--------
See examples/benchmark_suite/ for ready-to-run benchmark & pipeline scripts:
  01_quickstart_native.py           — Basic benchmark run
  03_pinn_burgers_full_pipeline.py  — Full PINN training with GPU + viz
  04_digital_twin_flow.py           — Live digital twin with anomaly detection
  05_surrogate_deeponet_multifield.py — DeepONet operator learning
  06_engineering_presets_showcase.py — Aerospace, automotive, datacenter presets
  07_xtfc_1d_ode.py                 — XtFC with TFC library
  08_hyperparameter_sweep_parallel.py — Parallel HP sweep
  09_full_pipeline_yaml.py          — End-to-end YAML pipeline
  10_datacenter_digital_twin.py     — Industrial digital twin
  12_physics_benchmark_suite.py     — Multi-architecture PINN Arena benchmark
  13_transfer_meta_benchmark.py     — Transfer & meta-learning benchmark

Feature examples:
  examples/pinn_solver/03_symbolic_pde_hard_bc.py     — Symbolic PDE + HardBC
  examples/architectures/60_new_architectures_demo.py — SIREN/ModMLP/AFNO/etc.
  examples/pinn_solver/06_domino_time_marching_demo.py — DoMINO + time-marching
  examples/geometry/07_csg_domain_demo.py             — CSG L-shape/annulus domains
  examples/numerical_solvers/11_cad_cfd_pipeline_demo.py — CAD→mesh→NS→PINN pipeline
"""

from __future__ import annotations

__version__ = "1.0.2"
__author__ = "pinneapple contributors"

# ---------------------------------------------------------------------------
# Convenience top-level imports
# ---------------------------------------------------------------------------

# Problem presets
try:
    from pinneapple_physics.pde_environment import get_preset, list_presets, register_preset
except Exception:  # pragma: no cover
    pass

# PDE family knowledge base (lives in pinneapple_environment.capabilities)
try:
    from pinneapple_physics.pde_environment import (
        get_pde_family,
        identify_pde,
        list_pde_families,
        suggest_problem_spec,
    )
except Exception:  # pragma: no cover
    pass

# Onboarding: the first hour (pinneapple_core.onboarding)
try:
    from pinneapple_core.onboarding import card, doctor, new_project, profiles, recommend

    def new(name: str, **kwargs):
        """Create a project of your own, outside this repository.

        ``pp.new("my_study", template="plain", preset="cpu_heatsink_thermal")`` writes a folder with
        a ``case.yaml`` you edit, a runner that uses the cheapest method that works, a README and a
        ``requirements.txt``; ``template`` is ``plain`` (no Python), ``research`` (metrics, checks and
        an experiment manifest) or ``cfd`` (a parameter sweep through the reference solver).
        """
        return new_project(name, **kwargs)

except Exception:  # pragma: no cover

    def new(name, **kwargs):
        raise ImportError("pinneapple_core.onboarding is not available in this installation")


# Model builder
try:
    from pinneapple_neural.architectures import ModelRegistry

    def _activate_plugins() -> None:
        """Give the installed plugins one chance to register before a registry is listed (#100).

        Runs once per process (``pinneapple_plugins.activate`` remembers), imports only enabled plugins, and swallows
        nothing else: a plugin that raises is a record in ``pp.plugins.doctor()``, never an exception here. Set
        ``PINNEAPPLE_PLUGINS=0`` to list only what this installation ships.
        """
        try:
            from pinneapple_plugins import activate

            activate()
        except Exception:  # noqa: BLE001 - a plugin must never break listing what is installed
            pass

    def list_models():
        """Return sorted list of all registered model names (built-in and from installed plugins)."""
        _activate_plugins()
        return ModelRegistry.list()

    def build_model(name: str, **kwargs):
        """Build a model by name from the model registry."""
        return ModelRegistry.build(name, **kwargs)

    from pinneapple_neural.architectures.base import load_checkpoint  # noqa: E402  (#941: one-call reload)

except Exception:  # pragma: no cover

    def list_models():
        return []

    def build_model(name, **kwargs):
        raise ImportError("pinneapple_models not available")


# Digital twin
try:
    from pinneapple_systems.digital_twin import DigitalTwin, DigitalTwinConfig, build_digital_twin
except Exception:  # pragma: no cover
    pass

# Inference
try:
    from pinneapple_neural.predictor import infer_on_grid_1d, infer_on_grid_2d
except Exception:  # pragma: no cover
    pass

# Training
try:
    from pinneapple_neural.trainer import (
        GradNormBalancer,
        LossRatioBalancer,
        NTKWeightBalancer,
        SelfAdaptiveWeights,
        SweepConfig,
        ThroughputMonitor,
        TrainConfig,
        Trainer,
        TwoPhaseConfig,
        TwoPhaseHistory,
        TwoPhaseTrainer,
        UnnormModel,
        WeightScheduler,
        WeightSchedulerConfig,
        batched_inference,
        best_device,
        count_gpus,
        gpu_info,
        maybe_compile,
        run_parallel_sweep,
    )
except Exception:  # pragma: no cover
    pass

# Data + Collocation + Active Learning
try:
    from pinneapple_data import (
        ActiveLearningConfig,
        AdaptiveCollocationTrainer,
        CollocationConfig,
        CollocationSampler,
        ResidualBasedAL,
    )
except Exception:  # pragma: no cover
    pass

# Geometry
try:
    from pinneapple_design.geometry import (
        ChannelDomain2D,
        ChannelWithObstacleDomain2D,
        LidDrivenCavityDomain2D,
        PhysicsDomain2D,
        annulus,
        circle,
        ellipse,
        rectangle,
    )
except Exception:  # pragma: no cover
    pass

# UQ
try:
    from pinneapple_analysis.uncertainty import (
        ConformalPredictor,
        EnsembleUQ,
        MCDropoutWrapper,
        uq_predict,
    )
except Exception:  # pragma: no cover
    pass

# Validation
try:
    from pinneapple_analysis.validation import PhysicsValidator, validate_model
except Exception:  # pragma: no cover
    pass

# Export
try:
    from pinneapple_tools.model_export import (
        export_csv,
        export_npz,
        export_onnx,
        export_torchscript,
    )
except Exception:  # pragma: no cover
    pass

# Design optimization
try:
    from pinneapple_design.design_optimizer import (
        BoxConstraint,
        CompositeObjective,
        ConstraintSet,
        DesignOptConfig,
        DesignOptimizerConfig,
        DesignOptLoop,
        DesignOptResult,
        DragObjective,
        MassConservationConstraint,
        ParetoFront,
        PhysicsSurrogate,
        PINNRefinement,
        StructuralObjective,
        SurrogateConfig,
        ThermalEfficiencyObjective,
        WeightMinimizationObjective,
        compute_pareto_front,
    )
except Exception:  # pragma: no cover
    pass

# Inverse problems
try:
    from pinneapple_analysis.inverse_problems import (
        CauchyMisfit,
        ComposedObsOperator,
        CompositeRegularizer,
        # EKI
        EKIConfig,
        EnsembleKalmanInversion,
        # Noise models
        GaussianMisfit,
        GlobalSensitivity,
        HeteroscedasticMisfit,
        HuberMisfit,
        IdentifiabilityAnalyzer,
        IntegralObsOperator,
        InverseProblemSolver,
        # Solver
        InverseSolverConfig,
        IteratedEKI,
        LCurveSelector,
        LinearObsOperator,
        # Sensitivity
        LocalSensitivity,
        # Observation operators
        PointObsOperator,
        SparsityRegularizer,
        StudentTMisfit,
        # Regularization
        TikhonovRegularizer,
        TotalVariationRegularizer,
    )
except Exception:  # pragma: no cover
    pass


# ---------------------------------------------------------------------------
# New features: Symbolic PDE compiler + BC enforcement (Features 1, 4, 5)
# ---------------------------------------------------------------------------
try:
    from pinneapple_physics.symbolic_pde import (
        DirichletBC,
        HardBC,
        NeumannBC,
        PeriodicBC,
        SymbolicPDE,
        auto_residual,
        pde_from_sympy,
    )
except Exception:  # pragma: no cover
    pass

# New architectures (Features 2, 3, 6, 7, 8)
try:
    from pinneapple_neural.architectures import (
        AFNO,
        SIREN,
        FourierFeatureEmbedding,
        HashGridEncoding,
        HashGridMLP,
        MeshGraphNet,
        ModifiedMLP,
        SineLayer,
    )
except Exception:  # pragma: no cover
    pass

# DoMINO domain decomposition (Feature 9)
try:
    from pinneapple_physics.pinn_solver import (
        DoMINO,
        Subdomain,
        SubdomainPINN,
    )
except Exception:  # pragma: no cover
    pass

# Advanced training: time-marching, DDP, causal (Features 11, 13, 14)
try:
    from pinneapple_neural.trainer import (
        CausalPINNTrainer,
        CausalWeightScheduler,
        DDPPINNTrainer,
        DDPTrainerConfig,
        TimeMarchingTrainer,
        get_rank,
        get_world_size,
        is_distributed,
    )
except Exception:  # pragma: no cover
    pass

# RANS turbulence presets (Feature 10)
try:
    from pinneapple_physics.pde_environment import (
        KOmegaSSTResiduals,
        SpalartAllmarasResiduals,
        get_rans_preset,
    )
except Exception:  # pragma: no cover
    pass

# CSG geometry (Feature 12)
try:
    from pinneapple_design.geometry import (
        CSGCircle,
        CSGDifference,
        CSGEllipse,
        CSGIntersection,
        CSGPolygon,
        CSGRectangle,
        CSGUnion,
        channel_with_hole,
        csg_annulus,
        lshape,
        t_junction,
    )
except Exception:  # pragma: no cover
    pass

# Unified problem description (geometry, physics, conditions, parameters with units and roles)
try:
    from pinneapple_physics.experiment import Experiment, ExperimentResult
    from pinneapple_physics.physical_problem import (
        Constraint,
        Fidelity,
        Objective,
        Parameter,
        PhysicalProblem,
        Quantity,
    )
    from pinneapple_physics.solving import (
        Comparison,
        MethodNotAvailable,
        Solution,
        compare,
        list_methods,
        register_method,
        solve,
    )
except Exception:  # pragma: no cover
    pass

# One constraint object, applied in training, in an optimizer and in a deployment guard (#221)
try:
    from pinneapple_physics.constraint_engine import (
        ConstraintCheck,
        ConstraintGuard,
        ConstraintReport,
        ConstraintViolation,
        optimizer_constraints,
    )
except Exception:  # pragma: no cover
    pass

# Streamline / isosurface post-processing (Feature 17)
try:
    from pinneapple_neural.predictor import (
        FlowVisualizer,
        compute_isosurface,
        compute_streamlines,
        plot_isosurface_3d,
        plot_streamlines_2d_from_model,
        plot_volume_slice,
    )
except Exception:  # pragma: no cover
    pass

# Multi-backend JAX support (Feature 15)
try:
    from pinneapple_tools.compute_backends import (
        Backend,
        JAXBackend,
        get_backend,
        jit_pinn,
        set_backend,
        vmap_residual,
    )
except Exception:  # pragma: no cover
    pass

# Differentiable dynamics: rigid body, MPM, particles (Feature 18)
try:
    from pinneapple_simulation.particle_dynamics import (
        MPMSimulator,
        MPMState,
        ParticleSystem,
        RigidBody,
        RigidBodyState,
        RigidBodySystem,
        SPHParticles,
    )
except Exception:  # pragma: no cover
    pass

# World foundation model integration (Feature 19)
try:
    from pinneapple_worldmodel import (
        PhysicsScenario,
        PhysicsWorldModel,
        WorldModelConfig,
        WorldModelDataset,
        WorldModelTrainer,
    )
except Exception:  # pragma: no cover
    pass

# Adjoint shape optimization (Feature 16)
try:
    from pinneapple_design.design_optimizer import (
        ContinuousAdjointSolver,
        DragAdjointObjective,
        ShapeParametrization,
        naca_parametric,
    )
except Exception:  # pragma: no cover
    pass

# CAD → mesh → NS CFD pipeline (Feature 20)
try:
    from pinneapple_simulation.numerical_solvers import (
        CADToCFDPipeline,
        CFDMesh,
        NSFlowSolver,
    )
except Exception:  # pragma: no cover
    pass

# ---------------------------------------------------------------------------
# Benchmark suite
# ---------------------------------------------------------------------------
try:
    from pinneapple_tools.benchmark_suite import (
        DEFAULT_MODELS,
        BenchmarkConfig,
        BenchmarkResult,
        BenchmarkTaskBase,
        ModelSpec,
        PINNArenaBenchmark,
    )
except Exception:  # pragma: no cover
    pass

# Transfer learning benchmark
try:
    from pinneapple_tools.benchmark_suite import (
        TransferBenchmarkConfig,
        TransferBenchmarkPipeline,
        TransferBenchmarkResult,
        TransferScenario,
    )
except Exception:  # pragma: no cover
    pass

# Meta-learning benchmark
try:
    from pinneapple_tools.benchmark_suite import (
        MetaBenchmarkConfig,
        MetaBenchmarkFamily,
        MetaBenchmarkPipeline,
        MetaBenchmarkResult,
    )
except Exception:  # pragma: no cover
    pass


# ---------------------------------------------------------------------------
# Quickstart helper
# ---------------------------------------------------------------------------


def quickstart(problem_id: str = "burgers_1d", **problem_kwargs):
    """
    Interactive quickstart that summarises a problem preset and its fields.

    Parameters
    ----------
    problem_id : str
        Name of the problem preset (e.g. "burgers_1d", "datacenter_airflow_2d").
    **problem_kwargs
        Extra parameters passed to the preset factory.

    Example
    -------
    >>> import pinneapple as pp
    >>> pp.quickstart("cpu_heatsink_thermal", q_cpu=200.0)
    """
    try:
        spec = get_preset(problem_id, **problem_kwargs)
    except Exception as e:
        print(f"[pinneapple] Could not load preset '{problem_id}': {e}")
        print(f"  Available presets: {list_presets()}")
        return

    border = "=" * 60
    # a preset built with default arguments may carry no id: show the name the user typed
    title = getattr(spec, "problem_id", "") or problem_id or getattr(spec, "name", "")
    coords = tuple(getattr(spec, "coords", ()) or ())
    tuple(getattr(spec, "fields", ()) or ())
    print(border)
    print(f"  pinneapple — Quickstart: {title}")
    print(border)
    print(f"  PDE kind    : {spec.pde.kind}")
    print(f"  Fields      : {spec.fields}")
    print(f"  Coordinates : {spec.coords}")
    print(f"  Domain      : {spec.domain_bounds}")
    conds = (
        ", ".join(f"{c.name} ({c.kind})" for c in spec.conditions) or "none"
    )  # not the dataclass reprs (#945)
    print(f"  Conditions  : {conds}")
    print(f"  Solver      : {spec.solver_spec.get('name', 'N/A')}")
    if spec.meta.get("description"):
        print(f"  Description : {spec.meta['description']}")
    if spec.meta.get("digital_twin_fields"):
        print(f"  DT fields   : {spec.meta['digital_twin_fields']}")
    print(border)
    print()
    method = "pinn"
    try:
        from pinneapple_core.onboarding.catalog import best_method

        method = best_method(problem_id)
    except Exception:  # pragma: no cover
        pass
    print("  Next steps:")
    print(f"  1. sol = pp.solve({problem_id!r}, method={method!r})      # one call, no setup")
    if method != "pinn":
        print(f"     # '{method}' needs no training; after it looks right, train a network:")
        print(f"     # sol = pp.solve({problem_id!r}, method='pinn', epochs=2000)")
    print("  2. print(sol.metadata())                       # what was solved, by which method")
    print(f"     X = np.random.rand(500, {len(coords)}); sol.predict(X)   # values anywhere")
    print(
        f"  3. pp.card({problem_id!r}){' ' * max(1, 22 - len(problem_id))}# what it takes and gives back"
    )
    print(f"  4. pp.compare({problem_id!r}, methods=['pinn'], reference={method!r})")
    print(f"  5. pp.new('my_study', preset={problem_id!r})      # a project you can grow")
    print(border)
    return spec


def info():
    """Print library version, device info, and available presets/models."""
    print(f"pinneapple v{__version__}")
    try:
        d = best_device()
        print(f"  Best device  : {d}")
        print(f"  GPUs         : {count_gpus()}")
        for g in gpu_info():
            print(
                f"    [{g['index']}] {g['name']}  {g['total_memory_GB']:.1f} GB  "
                f"CC={g['compute_capability']}"
            )
    except Exception:
        pass

    try:
        presets = list_presets()
        print(f"  Problem presets  : {len(presets)}")
    except Exception:
        pass

    try:
        models = list_models()
        print(f"  Registered models: {len(models)}")
    except Exception:
        pass

    import importlib
    import importlib.util

    # Subpackages: imported for real, so a missing one is a bug, not a missing extra.
    packages = {
        "pinneapple_analysis.uncertainty": "Uncertainty quantification",
        "pinneapple_adaptation.transfer_learning": "Transfer learning",
        "pinneapple_adaptation.meta_learning": "Meta-learning (MAML/Reptile)",
        "pinneapple_analysis.validation": "Physical validation",
        "pinneapple_tools.model_export": "Model export (ONNX/TorchScript)",
        "pinneapple_quantum": "Hybrid classical–quantum ML (PQM)",
        "pinneapple_physics.symbolic_pde": "Symbolic PDE compiler + HardBC/PeriodicBC",
        "pinneapple_tools.compute_backends": "Multi-backend (PyTorch + JAX)",
        "pinneapple_simulation.particle_dynamics": "Differentiable dynamics (rigid body, MPM, SPH)",
        "pinneapple_worldmodel": "Physics world models",
        "pinneapple_decision": "Decision layer (which experiment to run next)",
    }
    print()
    print("  Packages:")
    for mod, desc in packages.items():
        try:
            importlib.import_module(mod)
            status = "OK"
        except ImportError as e:
            status = f"import failed: {e}"
        except Exception as e:
            status = f"error: {e}"
        print(f"    {mod:<42} [{status}]  — {desc}")

    # Optional third-party dependencies, with the pip extra that installs each.
    optional = [
        ("jax", "jax_cfd"),
        ("pyvista", "pyvista"),
        ("matplotlib", "viz"),
        ("cadquery", "cad"),
        ("trimesh", "geom"),
        ("onnx", "export"),
        ("fastapi", "serve"),
        ("mujoco", "mujoco"),
    ]
    print()
    print("  Optional dependencies:")
    for dist, extra in optional:
        ok = importlib.util.find_spec(dist) is not None
        hint = "" if ok else f'  → pip install "pinneapple[{extra}]"'
        print(f"    {dist:<12} [{'OK' if ok else 'not installed'}]{hint}")

    print()
    print("  What now:")
    print(
        "    pp.doctor('start')                        # is this machine ready? (start|cfd|research|enterprise)"
    )
    print(
        "    pp.recommend('your problem in a sentence')  # which preset, method and model, and why"
    )
    print("    pp.card('burgers_1d')                     # what a preset takes and gives back")
    print("    pp.new('my_study')                        # a project of your own")
    print(
        "    GETTING_STARTED.md                        # thirteen recipes, with the output they print"
    )


# ---------------------------------------------------------------------------
# Lazy submodule access (pinneapple.train, pinneapple.models, etc.)
# ---------------------------------------------------------------------------

import importlib as _importlib  # noqa: E402

_SUBMODULES = {
    # core
    "env": "pinneapple_physics.pde_environment",
    "physics": "pinneapple_physics.composable",
    "inverse": "pinneapple_analysis.inverse_problems",
    # surrogate in the loop: pp.optimize.loop(space, surrogate, solver, budget=N) (#297)
    "optimize": "pinneapple_analysis.surrogate_loop",
    "design_opt": "pinneapple_design.design_optimizer",
    # requirements in words -> a validated geometry IR -> a real B-rep part, built and gated
    # (pinneapple_design/generative): the model proposes, the IR refuses, the kernel builds, the gate decides
    "generative": "pinneapple_design.generative",
    "models": "pinneapple_models",
    "train": "pinneapple_train",
    "solvers": "pinneapple_solvers",
    "data": "pinneapple_data",
    "geom": "pinneapple_design.geometry",
    "inference": "pinneapple_neural.predictor",
    "pinn": "pinneapple_physics.pinn_solver",
    # FokasNets: a lifted PINN whose missing boundary data are completed from the Global Relation (arXiv:2611.33549)
    "fokasnets": "pinneapple_physics.fokasnets",
    # structural dynamics alone: pa.structure.MassSpringDamper (one DOF) and ChainSystem (n DOF)
    "structure": "pinneapple_physics.mechanical",
    "dt": "pinneapple_systems.digital_twin",
    "arena": "pinneapple_arena",
    # the surrogate factory: pp.surrogates.SurrogateFactory(...).data(...).architectures(...).run()
    "surrogates": "pinneapple_arena.factory",
    # advanced
    "uq": "pinneapple_analysis.uncertainty",
    "transfer": "pinneapple_adaptation.transfer_learning",
    "meta": "pinneapple_adaptation.meta_learning",
    "export": "pinneapple_tools.model_export",
    # the surrogate-model pipeline: problem -> data -> model -> verification -> export (pinneapple_pipeline)
    "pipeline": "pinneapple.pipeline",
    "surrogate": "pinneapple.surrogate",
    # the unified namespaces, each a door onto one implementation rather than a second one
    # (docs/program/ROADMAP.md): the region a problem is posed on, the shape whose boundary is
    # named, the discretisation of it, and the declarative specification of the case
    "domain": "pinneapple.domain",
    "geometry": "pinneapple.geometry",
    "mesh": "pinneapple.mesh",
    "problem": "pinneapple.problem",
    # the terms a physics loss is made of, the balancers that weight them, and the per-term record
    "losses": "pinneapple.losses",
    # a physics dataset as one schema, and which formats this build can read
    "dataset": "pinneapple.dataset",
    # one report from one source, in the formats this build can write
    "report": "pinneapple.report",
    # the remaining unified namespaces, each a door onto one implementation
    "twin": "pinneapple.twin",
    "visualize": "pinneapple.visualize",
    "compute": "pinneapple.compute",
    "deploy": "pinneapple.deploy",
    "discover": "pinneapple.discover",
    "components": "pinneapple.components",
    "multiphysics": "pinneapple.multiphysics",
    "training": "pinneapple.training",
    "equations": "pinneapple.equations",
    "materials": "pinneapple.materials",
    # the estimator contract: any classical/neural model behind fit/predict/save/load (#1950-#1953)
    "estimators": "pinneapple_estimators",
    # quantum
    "quantum": "pinneapple_quantum",
    # new features (v0.5)
    "symbolic": "pinneapple_physics.symbolic_pde",
    "backend": "pinneapple_tools.compute_backends",
    # native execution backends behind one C ABI (C/C++ now; Rust/Fortran speak the same header)
    "native": "pinneapple_core.native",
    "dynamics": "pinneapple_simulation.particle_dynamics",
    "worldmodel": "pinneapple_worldmodel",
    # decision layer (which experiment to run next)
    "decision": "pinneapple_decision",
    # Bayesian optimization and sequential design of experiments (#102)
    "bayesopt": "pinneapple_analysis.bayesopt",
    # simulation campaign: thousands of runs through one queue, with content addressing, retries and accounting
    "campaign": "pinneapple_orchestration.campaign",
    # one error-metric convention for the whole library
    "metrics": "pinneapple_physics.metrics",
    # reproducing a recorded run: reproduced / divergent / refused (#1480)
    "experiments": "pinneapple_physics.experiments",
    # 3D studio: any geometry and its fields -> glTF/USD/STL, Blender renders, browser viewer
    "viz": "pinneapple_tools.visualization.studio",
    # external flow around any body in OpenFOAM (STL -> mesh -> forces, skin fields, streamlines, slices)
    "cfd": "pinneapple_simulation.numerical_solvers.external_flow",
    "benchmark": "pinneapple_analysis.benchmark",
    # the linear-algebra layer: operators, POD, modal analysis, Krylov, condition estimate, adjoint (#202)
    "linalg": "pinneapple_analysis.linalg",
    # automatic scaling and conditioning: coordinates, fields, residual weights and Re/Pe groups (#206)
    "condition": "pinneapple_analysis.condition",
    # CalculiX studies: gmsh or hexahedral meshes, sets by geometry, static / modal / buckling / heat, results
    "fea": "pinneapple_simulation.external_solvers.calculix.study",
    # CAE files: OpenFOAM, CalculiX/Abaqus, Gmsh, VTK readers, mesh quality, comparison, neutral dataset
    "cae": "pinneapple_data.cae",
    # closed bodies for flow studies (Ahmed body, sphere, cylinder, box)
    "bodies": "pinneapple_design.geometry.bodies",
    # geometry library: realistic parametric 3-D geometries (airliner, F1 car, VIPER, wind turbine, ship, ...)
    # with the code that regenerates them and ready-made STL / glTF / STEP / USD / OBJ files
    "geometries": "pinneapple_design.geometry_library",
    # data and process security: manifests, signatures, provenance, audit trail, privacy/DP, model scanning
    "security": "pinneapple_security",
    # verification layer of Veriphysics: Decision Record, evidence report, applicability map, robustness, recommendation
    "veriphysics": "pinneapple_veriphysics",
    # Earth-system blocks: shallow water on the sphere (Williamson cases), Richards equation, two-layer climate EBM
    "geophysics": "pinneapple_simulation.geophysics",
    # adaptive ensembles of physics models (FNO, PINN, GNN, solvers): online selection / combination
    "ensemble": "pinneapple_physics.ensemble",
    # physics audit: assumptions, validity monitor, physics-aware routing, failure attribution, knowledge graph
    "physics_audit": "pinneapple_physics.physics_audit",
    # PT-symmetric dimers and chains, exceptional points, EP-tuning no-go check
    "non_hermitian": "pinneapple_physics.non_hermitian",
    # molecular visualisation: proteins on metal surfaces, stills, MP4 trajectories, MD dashboards, glTF
    "molecular": "pinneapple_tools.visualization.molecular",
    # qualitative preview: physical impact of geometry / part changes before the quantitative analysis
    "qualitative": "pinneapple_design.qualitative",
    # data assimilation: 4D-Var through autograd, Lorenz-96/63
    "assimilation": "pinneapple_analysis.data_assimilation",
    # planetary wheels: soils with provenance, Wong-Reece + grousers / multi-pass / lateral, testbed, PINN surrogate
    "terramechanics": "pinneapple_simulation.terramechanics",
    # floating-base multibody trees with revolute joints (reduced coordinates, implicit stepping)
    "multibody": "pinneapple_simulation.multibody",
    # wheeled planetary vehicles: spec + CAD + multibody + terramechanics simulator; NASA VIPER from public figures
    "vehicle": "pinneapple_simulation.vehicle",
    # animation-centred dashboards: animation + synced charts + KPI tiles + parameters -> HTML, PNG, GIF/MP4
    "dashboard": "pinneapple_tools.visualization.dashboard",
    # Field, Mesh, Domain, Geometry primitives
    "core": "pinneapple_core",
    # the formal types a problem, a dataset and a model card are filled into, and their published JSON schema (#204)
    "ontology": "pinneapple_core.ontology",
    "loss": "pinneapple_core.loss",
    "transforms": "pinneapple_core.transforms",
    "distributed": "pinneapple_core.distributed",
    "artifact": "pinneapple_core.artifact",
    "registry": "pinneapple_core.registry",
    "func": "pinneapple_core.func",
    # positional astronomy, satellites, small bodies, space weather, stellar ML, orbit PINNs (validated vs JPL/USNO)
    "astro": "pinneapple_physics.astro",
    # model zoo: pre-trained, verified models (load / predict / evaluate / validate / benchmark / finetune)
    "zoo": "pinneapple_hub.zoo",
    # dataset hub: verified datasets with schema, splits, checksums, caching and lazy download
    "datasets": "pinneapple_hub.zoo.datasets",
    # helpers consolidated from apps, examples and satellite repos (docs/dev/LIBRARY_CONSOLIDATION.md)
    "uncertainty": "pinneapple_analysis.uncertainty",
    # global and local sensitivity: Sobol with intervals, Morris, effect curves, autodiff derivatives, freeze rule
    "sensitivity": "pinneapple_analysis.sensitivity",
    "closed_form": "pinneapple_physics.closed_form",
    "excitation": "pinneapple_systems.excitation",
    "reporting": "pinneapple_tools.reporting",
    # electromagnetics: Maxwell references, media, statics, waves, Mie, machine and eddy-current FEM
    "em": "pinneapple_simulation.electromagnetics",
    # physics checks of electromagnetic fields (Gauss, Faraday, Ampere-Maxwell, Poynting, passivity)
    "maxwell": "pinneapple_physics.maxwell_checks",
    # industrial presets: engineering cases set up, solved and validated (pp.presets.load(name).run(...))
    "presets": "pinneapple_presets",
    # industrial intelligence: constrained process optimisation (#1836) and multiobjective design (#1840) on the
    # library's own models -- pp.industrial.optimize_process(), pp.industrial.design_front()
    "industrial": "pinneapple_industrial",
    # science by area: experiments (academic / research, theory / practice, 0-D to 3-D + time) and the atlas
    "science": "pinneapple_science",
    # speculative physics and engineering: what-if questions, plausibility classes and the Futures Lab's three
    # demonstrators, built as an application layer on pinneapple_science
    "futures": "pinneapple_futures",
    # derivative trees from a potential: Legendre transforms, Maxwell relations, consistency checks, adapters
    "potential": "pinneapple_physics.potential",
    # plugins installed from packages (the `pinneapple.plugins` entry point): list, inspect, doctor, enable, disable
    "plugins": "pinneapple_plugins",
}

# Lazy functions: resolved on first access, so ``import pinneapple`` does not
# import their package. ``pinneapple_decision`` itself does not import torch.
_LAZY_ATTRS = {
    "ComputeBudget": ("pinneapple_analysis.cost.equal_budget", "ComputeBudget"),
    # physics checks of a field on a grid -> trust card with a deploy decision
    "trust_card": ("pinneapple_analysis.trust.field_card", "trust_card"),
    # the trust layer as one object (#345): in-domain, horizon, residuals per law, the readings, the calibrated
    # interval and the provenance, with to_json() and badge() -- pp.trust(model, data, problem) -> Trust
    "trust": ("pinneapple_analysis.trust.adapters", "trust"),
    # one call, one validation report with credibility levels (#696)
    # (also the old pp.validate namespace: pp.validate.PhysicsValidator still resolves)
    "validate": ("pinneapple_analysis.validation.validate", "pp_validate"),
    "PhysicsOptimizer": ("pinneapple_core.optim", "PhysicsOptimizer"),
    # the .ppx container: one file carrying a result, its problem, units, environment and provenance
    "Artifact": ("pinneapple_core.artifact", "Artifact"),
    "save": ("pinneapple_core.artifact", "save"),
    "load": ("pinneapple_core.artifact", "load"),
    "verify_artifact": ("pinneapple_core.artifact", "verify"),
    # one registry protocol for every extensible object type (X16, #200)
    "register": ("pinneapple_core.registry", "register"),
    "unregister": ("pinneapple_core.registry", "unregister"),
    "registered": ("pinneapple_core.registry", "registered"),
    "resolve": ("pinneapple_core.registry", "resolve"),
    "Registry": ("pinneapple_core.registry", "Registry"),
    # one read-only catalogue over every kind, and over the lists that used to disagree (#1478)
    "catalog": ("pinneapple_core.catalog", "catalog"),
    "compile": ("pinneapple_physics.compile_api", "compile"),
    "design": ("pinneapple_design.intent", "design"),
    # requirements -> a built and gated CAD part (pp.generative.generate_part keeps the whole result)
    "generate_part": ("pinneapple_design.generative", "generate_part"),
    # one estimator over EKF / UKF / EnKF / particle, for the sensor -> state -> correction loop (#215)
    "StateEstimator": ("pinneapple_analysis.state_estimation", "StateEstimator"),
    # which simulation to run next: Bayesian optimization with constraints (#102)
    "BayesianOptimizer": ("pinneapple_analysis.bayesopt", "BayesianOptimizer"),
    # one dimension for every term of an equation, checked before training (#205)
    # hybrid: known physics (or a ROM surrogate) plus a learned closure of what it does not explain (#211)
    "HybridModel": ("pinneapple_neural.hybrid_closure", "HybridModel"),
    "ClosureBlock": ("pinneapple_neural.hybrid_closure", "ClosureBlock"),
    # event-driven simulation: an impact, a valve opening, a failure threshold (#210)
    "Event": ("pinneapple_simulation.events", "Event"),
    "Reaction": ("pinneapple_simulation.events", "Reaction"),
    "run_events": ("pinneapple_simulation.events", "run_events"),
    "check_dimensions": ("pinneapple_physics.dimensions", "check_dimensions"),
    # a tensor that knows its name, unit, domain and components, and refuses m/s + Pa (X2, #186)
    # data readiness: may this dataset start a training run? and the engineering review record (#1491, #1493)
    "readiness": ("pinneapple_data.readiness", "readiness"),
    "require_readiness": ("pinneapple_data.readiness", "require"),
    "ReadinessError": ("pinneapple_data.readiness", "ReadinessError"),
    "ReviewRecord": ("pinneapple_data.review", "ReviewRecord"),
    "ReviewStore": ("pinneapple_data.review", "ReviewStore"),
    "approval_for": ("pinneapple_data.review", "approval_for"),
    "tensor": ("pinneapple_core.physics_tensor", "tensor"),
    "PhysicsTensor": ("pinneapple_core.physics_tensor", "PhysicsTensor"),
    "study": ("pinneapple_intent", "study"),
    "compile_study": ("pinneapple_intent", "compile_study"),
    # a problem in words -> the study pipeline it needs, as a diagram and as JSON (pinneapple_advisor)
    "advise": ("pinneapple_advisor", "advise"),
    "PhysicsModule": ("pinneapple_core.module", "PhysicsModule"),
    "Sequential": ("pinneapple_core.module", "Sequential"),
    "SolverModule": ("pinneapple_core.module", "SolverModule"),
    "Hybrid": ("pinneapple_core.module", "Hybrid"),
    "get_physics_backend": ("pinneapple_core.backend", "get_physics_backend"),
    "use_backend": ("pinneapple_core.backend", "use_backend"),
    "grad": ("pinneapple_core.operators", "grad"),
    "div": ("pinneapple_core.operators", "div"),
    "curl": ("pinneapple_core.operators", "curl"),
    "laplacian": ("pinneapple_core.operators", "laplacian"),
    "jacobian": ("pinneapple_core.operators", "jacobian"),
    "hessian": ("pinneapple_core.operators", "hessian"),
    "integrate": ("pinneapple_core.operators", "integrate"),
    "flux": ("pinneapple_core.operators", "flux"),
    "decide": ("pinneapple_decision.api", "decide"),
    "execute": ("pinneapple_decision.api", "execute"),
    "verify": ("pinneapple_decision.api", "verify"),
    "run_tree": ("pinneapple_decision.api", "run_tree"),
    "decision_engine": ("pinneapple_decision.api", "decision_engine"),
    # helpers consolidated from apps, examples and satellite repos (docs/dev/LIBRARY_CONSOLIDATION.md)
    "as_tensor": ("pinneapple_neural.utils", "as_tensor"),
    "to_jsonable": ("pinneapple_core.jsonable", "to_jsonable"),
    "dominant_frequency": ("pinneapple_physics.physics_audit.regime", "dominant_frequency"),
    "assess_drift": ("pinneapple_analysis.uncertainty.drift", "assess_drift"),
    "propagate_tolerances": ("pinneapple_analysis.uncertainty.tolerance", "propagate"),
    "propagate_uncertainty": ("pinneapple_analysis.uncertainty.tolerance", "propagate_space"),
    "conformal_study": ("pinneapple_analysis.uncertainty.conformal_study", "conformal_study"),
    "sobol_indices": ("pinneapple_analysis.sensitivity.sobol", "sobol_indices"),
    "StudyModel": ("pinneapple_analysis.study_models", "StudyModel"),
    "score_against_reference": (
        "pinneapple_analysis.verification.physics_confidence_score",
        "score_against_reference",
    ),
    # The analysis contract: a calculation that declares its inputs, never raises at the caller and words its
    # own finding in English or Portuguese (pinneapple_core/analysis)
    "analysis": ("pinneapple_core.analysis", "analysis"),
    "analyses": ("pinneapple_core.analysis", "analyses"),
    "run_analysis": ("pinneapple_core.analysis", "run_analysis"),
    "analysis_card": ("pinneapple_core.analysis", "analysis_card"),
    "check_analysis": ("pinneapple_core.analysis", "check_analysis"),
    # the surrogate-model pipeline (pinneapple_pipeline), one object for the whole cycle
    "SurrogatePipeline": ("pinneapple_pipeline", "SurrogatePipeline"),
    # the pipeline's own configuration; pp.SurrogateConfig is pinneapple_design's (they are different objects)
    "PipelineConfig": ("pinneapple_pipeline", "PipelineConfig"),
    "PipelineRejected": ("pinneapple_pipeline", "PipelineRejected"),
    "PipelineFailed": ("pinneapple_pipeline", "PipelineFailed"),
}


def __getattr__(name: str):
    """Enable lazy access: ``pinneapple.train`` → pinneapple_train,
    ``pinneapple.decide`` → pinneapple_decision.api.decide."""
    if name in _SUBMODULES:
        mod = _importlib.import_module(_SUBMODULES[name])
        globals()[name] = mod
        return mod
    if name in _LAZY_ATTRS:
        module_name, attr = _LAZY_ATTRS[name]
        obj = getattr(_importlib.import_module(module_name), attr)
        globals()[name] = obj
        return obj
    raise AttributeError(f"module 'pinneapple' has no attribute '{name}'")


__all__ = [
    "__version__",
    # Problem
    "get_preset",
    "list_presets",
    "register_preset",
    "PhysicalProblem",
    "Parameter",
    "Quantity",
    "Fidelity",
    "Objective",
    # Front door: solve, compare, run reproducible experiments, score with one metrics convention
    "solve",
    "compare",
    "Solution",
    "Comparison",
    "MethodNotAvailable",
    "register_method",
    "list_methods",
    "Experiment",
    "ExperimentResult",
    "metrics",
    "StateEstimator",
    "experiments",
    # surrogate in the loop with a verification budget (#297)
    "optimize",
    # PDE knowledge base
    "list_pde_families",
    "get_pde_family",
    "identify_pde",
    "suggest_problem_spec",
    # First hour: is this machine ready, what should I run, what does it take, where do I put it
    "doctor",
    "profiles",
    "recommend",
    "card",
    "new",
    # Models
    "list_models",
    "build_model",
    "load_checkpoint",
    # Training
    "Trainer",
    "TrainConfig",
    "best_device",
    "count_gpus",
    "gpu_info",
    "maybe_compile",
    "batched_inference",
    "run_parallel_sweep",
    "SweepConfig",
    "ThroughputMonitor",
    "WeightScheduler",
    "WeightSchedulerConfig",
    "SelfAdaptiveWeights",
    "GradNormBalancer",
    "LossRatioBalancer",
    "NTKWeightBalancer",
    "TwoPhaseTrainer",
    "TwoPhaseConfig",
    "TwoPhaseHistory",
    "UnnormModel",
    # Digital twin
    "DigitalTwin",
    "DigitalTwinConfig",
    "build_digital_twin",
    # Inference
    "infer_on_grid_1d",
    "infer_on_grid_2d",
    # Data + Active Learning
    "CollocationSampler",
    "CollocationConfig",
    "ActiveLearningConfig",
    "ResidualBasedAL",
    "AdaptiveCollocationTrainer",
    # Geometry
    "circle",
    "rectangle",
    "ellipse",
    "annulus",
    "ChannelDomain2D",
    "ChannelWithObstacleDomain2D",
    "LidDrivenCavityDomain2D",
    "PhysicsDomain2D",
    # UQ
    "MCDropoutWrapper",
    "EnsembleUQ",
    "ConformalPredictor",
    "uq_predict",
    # Validation
    "PhysicsValidator",
    "validate_model",
    # Export
    "export_torchscript",
    "export_onnx",
    "export_csv",
    "export_npz",
    # The .ppx container: a result with its problem, units, environment and provenance, reproducible elsewhere
    "Artifact",
    "save",
    "load",
    "verify_artifact",
    # a tensor that knows its name, unit, domain and components (X2, #186)
    "tensor",
    "PhysicsTensor",
    # readiness gate and engineering review (PDI, #1491/#1493)
    "readiness",
    "require_readiness",
    "ReadinessError",
    "ReviewRecord",
    "ReviewStore",
    # One registry protocol for every extensible object type (X16)
    "register",
    "unregister",
    "registered",
    "resolve",
    "Registry",
    "catalog",
    # plugins installed from packages: the entry point, the contract and the diagnostics (K1/E3, #100/#1474)
    "plugins",
    # Dimensional consistency of an equation before training (X21, #205)
    "check_dimensions",
    # Event-driven simulation: condition and action, located between steps (X26, #210)
    "Event",
    "Reaction",
    "run_events",
    # Hybrid: base (physics or ROM) plus a learned closure of the residual (X27, #211)
    "HybridModel",
    "ClosureBlock",
    # Bayesian optimization and sequential design of experiments (K3, #102)
    "BayesianOptimizer",
    "bayesopt",
    # Inverse problems
    "GaussianMisfit",
    "HuberMisfit",
    "CauchyMisfit",
    "StudentTMisfit",
    "HeteroscedasticMisfit",
    "TikhonovRegularizer",
    "SparsityRegularizer",
    "TotalVariationRegularizer",
    "CompositeRegularizer",
    "LCurveSelector",
    "PointObsOperator",
    "LinearObsOperator",
    "IntegralObsOperator",
    "ComposedObsOperator",
    "LocalSensitivity",
    "IdentifiabilityAnalyzer",
    "GlobalSensitivity",
    "EKIConfig",
    "EnsembleKalmanInversion",
    "IteratedEKI",
    "InverseSolverConfig",
    "InverseProblemSolver",
    # Helpers
    "quickstart",
    "info",
    # Design optimization
    "DesignOptLoop",
    "DesignOptConfig",
    "DesignOptResult",
    "PhysicsSurrogate",
    "SurrogateConfig",
    "DragObjective",
    "ThermalEfficiencyObjective",
    "StructuralObjective",
    "WeightMinimizationObjective",
    "CompositeObjective",
    "BoxConstraint",
    "MassConservationConstraint",
    "ConstraintSet",
    # One constraint object applied in training, in an optimizer and in a deploy guard (X34, #221)
    "Constraint",
    "ConstraintCheck",
    "ConstraintReport",
    "ConstraintViolation",
    "ConstraintGuard",
    "optimizer_constraints",
    "DesignOptimizerConfig",
    "ParetoFront",
    "compute_pareto_front",
    "PINNRefinement",
    # Benchmark suite
    "PINNArenaBenchmark",
    "BenchmarkConfig",
    "BenchmarkResult",
    "BenchmarkTaskBase",
    "ModelSpec",
    "DEFAULT_MODELS",
    # Transfer learning benchmark
    "TransferBenchmarkPipeline",
    "TransferBenchmarkConfig",
    "TransferBenchmarkResult",
    "TransferScenario",
    # Meta-learning benchmark
    "MetaBenchmarkPipeline",
    "MetaBenchmarkConfig",
    "MetaBenchmarkResult",
    "MetaBenchmarkFamily",
    # Lazy submodule aliases (core)
    "env",
    "models",
    "train",
    "solvers",
    "data",
    "geom",
    "inference",
    "pinn",
    "dt",
    "arena",
    "design_opt",
    # requirements in words to a built and gated CAD part: pp.generative, pp.generate_part
    "generative",
    "generate_part",
    # The unified namespaces of the 44-phase program: the region, the shape with named
    # boundaries, the discretisation, and the declarative specification of a case
    "domain",
    "geometry",
    "mesh",
    "problem",
    "losses",
    "dataset",
    "report",
    "twin",
    "visualize",
    "compute",
    "deploy",
    "discover",
    "components",
    "multiphysics",
    "training",
    "equations",
    "materials",
    # Lazy submodule aliases (advanced)
    "uq",
    "transfer",
    "meta",
    "validate",
    "export",
    # linear algebra (#202) and the conditioning layer (#206)
    "linalg",
    "condition",
    # Quantum
    "quantum",
    # ---- v0.5 new features ----
    # Symbolic PDE compiler + BC (Features 1, 4, 5)
    "SymbolicPDE",
    "pde_from_sympy",
    "auto_residual",
    "HardBC",
    "PeriodicBC",
    "DirichletBC",
    "NeumannBC",
    # New architectures (Features 2, 3, 6, 7, 8)
    "SIREN",
    "SineLayer",
    "ModifiedMLP",
    "FourierFeatureEmbedding",
    "HashGridEncoding",
    "HashGridMLP",
    "MeshGraphNet",
    "AFNO",
    # Domain decomposition PINN (Feature 9)
    "DoMINO",
    "Subdomain",
    "SubdomainPINN",
    # Advanced training (Features 11, 13, 14)
    "TimeMarchingTrainer",
    "DDPTrainerConfig",
    "DDPPINNTrainer",
    "is_distributed",
    "get_rank",
    "get_world_size",
    "CausalWeightScheduler",
    "CausalPINNTrainer",
    # RANS turbulence (Feature 10)
    "KOmegaSSTResiduals",
    "SpalartAllmarasResiduals",
    "get_rans_preset",
    # CSG geometry (Feature 12)
    "CSGRectangle",
    "CSGCircle",
    "CSGEllipse",
    "CSGPolygon",
    "CSGUnion",
    "CSGIntersection",
    "CSGDifference",
    "lshape",
    "csg_annulus",
    "channel_with_hole",
    "t_junction",
    # Post-processing viz (Feature 17)
    "FlowVisualizer",
    "compute_streamlines",
    "compute_isosurface",
    "plot_streamlines_2d_from_model",
    "plot_isosurface_3d",
    "plot_volume_slice",
    # Multi-backend (Feature 15)
    "get_backend",
    "set_backend",
    "Backend",
    "JAXBackend",
    "jit_pinn",
    "vmap_residual",
    # Dynamics (Feature 18)
    "RigidBody",
    "RigidBodySystem",
    "RigidBodyState",
    "MPMSimulator",
    "MPMState",
    "SPHParticles",
    "ParticleSystem",
    # World model (Feature 19)
    "PhysicsWorldModel",
    "WorldModelConfig",
    "WorldModelDataset",
    "WorldModelTrainer",
    "PhysicsScenario",
    # Adjoint shape opt (Feature 16)
    "ContinuousAdjointSolver",
    "ShapeParametrization",
    "DragAdjointObjective",
    "naca_parametric",
    # CAD → CFD (Feature 20)
    "CFDMesh",
    "NSFlowSolver",
    "CADToCFDPipeline",
    # Surrogate pipeline: problem -> data -> model -> verification -> export
    "SurrogatePipeline",
    "PipelineConfig",
    "PipelineRejected",
    "PipelineFailed",
    "pipeline",
    # Lazy submodule aliases (v0.5)
    "symbolic",
    "backend",
    "dynamics",
    "worldmodel",
    # Decision layer (lazy): which physics-AI experiment to run next
    "decision",
    "decide",
    "execute",
    "verify",
    "run_tree",
    "decision_engine",
    # Analysis contract (lazy): what a calculation takes, what it gives back, the sentence it words
    "analysis",
    "analyses",
    "run_analysis",
    "analysis_card",
    "check_analysis",
]
