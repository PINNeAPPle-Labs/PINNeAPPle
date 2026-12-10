"""pinneapple_arena — YAML/JSON-driven multi-model physics benchmark runner.

Features
--------
  * ALL pinneapple_neural models via ModelRegistry.build() (~80+ architectures)
  * pinneapple_physics compiled losses (when physics_preset is set)
  * pinneapple_data datasets (DatasetConfig)
  * pinneapple_analysis inverse problems (InverseConfig.enabled=True)
  * pinneapple_analysis UQ (UQConfig.enabled=True)

Quick start
-----------
    from pinneapple_arena import Arena

    arena = Arena.from_yaml("my_benchmark.yaml")
    arena.run()

    # programmatic:
    from pinneapple_arena import ArenaConfig
    cfg = ArenaConfig.from_dict({
        "problem": {"name": "kovasznay_ns", "params": {"re": 40.0}},
        "models": [
            {"name": "VanillaPINN", "type": "vanilla_pinn",
             "network": {"hidden": [128, 128, 128, 128]},
             "training": {"epochs": 2000, "lr": 5e-4}},
            {"name": "FNO-2D", "type": "fno2d",
             "training": {"epochs": 600, "lr": 1e-3}},
            {"name": "MeshGraphNet", "type": "meshgraphnet",
             "training": {"epochs": 600, "lr": 1e-3}},
        ],
        "output": {"dir": "outputs/", "prefix": "benchmark"},
    })
    Arena(cfg).run()

Dataset mode
------------
    cfg = ArenaConfig.from_dict({
        "problem": {"name": "kovasznay_ns", "params": {}},
        "dataset": {
            "dataset_id": "navier_stokes_2d",
            "input_fields": ["x", "y"],
            "output_fields": ["u", "v"],
            "n_train": 2000,
        },
        "models": [...],
    })

With UQ
-------
    cfg = ArenaConfig.from_dict({
        ...,
        "uq": {"enabled": True, "method": "mc_dropout", "n_samples": 50},
    })

Decision mode (the decision engine picks which models to train)
---------------------------------------------------------------
    report = Arena(cfg).run_decision(budget=2)   # at most 2 models trained
    # or in the config: "decision": {"enabled": True, "budget": 2}
    # see pinneapple_arena/decision_mode.py and pinneapple_decision/README.md

With inverse problem
--------------------
    cfg = ArenaConfig.from_dict({
        ...,
        "inverse": {"enabled": True, "params": ["re"], "n_iters": 1000},
    })
"""
from .arena import Arena, physics_aware_rank, rank_by_accuracy
from .config import (
    ArenaConfig,
    DatasetConfig,
    DecisionConfig,
    InverseConfig,
    ModelConfig,
    NetworkConfig,
    OutputConfig,
    ProblemConfig,
    TrainingConfig,
    UQConfig,
)
from .custom_builder import EasyArenaProblem, define_problem
from .dataset_bench import (
    DATASET_PRESETS,
    benchmark_dataset,
    get_benchmark_preset,
    list_benchmarks,
)
from .dataset_problems import DatasetProblem
from .decision_mode import ArenaDecisionReport, ArenaExecutor, run_decision_mode
from .draft import ArenaDraft, draft_arena_config
from .model_factory import (
    build_model,
    is_graph_model,
    is_inverse_model,
    is_operator_model,
    is_pinn_model,
)
from .nas import (
    DEFAULT_CANDIDATES,
    ArchitectureCandidate,
    ArchitectureSearchSpace,
    NASResult,
    search_architecture,
)
from .problems import (
    ArenaProblem,
    get_problem,
    list_problems,
    list_problems_by_domain,
    register_problem,
)
from .trainer import (
    TrainResult,
    evaluate_model,
    load_pinneapple_dataset,
    run_inverse,
    run_uq,
    train_graph,
    train_pinn,
    train_supervised,
)
from .visualizer import (
    plot_field_comparison,
    plot_loss_curves,
    plot_metrics_table,
    plot_streamlines,
    plot_uq,
)

__version__ = "0.2.0"

__all__ = [
    # config
    "ArenaConfig", "ProblemConfig", "ModelConfig",
    "NetworkConfig", "TrainingConfig", "OutputConfig",
    "InverseConfig", "UQConfig", "DatasetConfig", "DecisionConfig",
    # main class
    "Arena",
    # decision mode (the decision engine picks which models to train)
    "ArenaDecisionReport", "ArenaExecutor", "run_decision_mode",
    # comparison / ranking
    "rank_by_accuracy", "physics_aware_rank",
    # problems
    "ArenaProblem", "get_problem", "register_problem",
    "list_problems", "list_problems_by_domain",
    # model building
    "build_model", "is_pinn_model", "is_graph_model",
    "is_operator_model", "is_inverse_model",
    # training / eval
    "TrainResult", "train_pinn", "train_supervised", "train_graph",
    "evaluate_model", "run_uq", "run_inverse", "load_pinneapple_dataset",
    # visualisation
    "plot_field_comparison", "plot_loss_curves", "plot_metrics_table",
    "plot_streamlines", "plot_uq",
    # high-level custom problem builder
    "define_problem", "EasyArenaProblem",
    # drafting a config from a description (checked, never generated)
    "ArenaDraft", "draft_arena_config",
    # dataset-backed problems and benchmarks
    "DatasetProblem",
    "DATASET_PRESETS", "benchmark_dataset", "list_benchmarks", "get_benchmark_preset",
    # field surrogates over many geometries (surface pressure, crash displacement sequences)
    "fieldbench",
    # the surrogate factory: one object from a folder of simulations to a trained, verified model
    "factory", "SurrogateFactory", "StudyResult", "FieldPredictor", "FactoryError",
    # architecture + hyperparameter search (NAS-over-a-fixed-catalog)
    "ArchitectureCandidate", "ArchitectureSearchSpace", "DEFAULT_CANDIDATES",
    "NASResult", "search_architecture",
]

# experimental (labs): see pinneapple_stability and docs/api_stability.md; nothing here changes behaviour
from pinneapple_stability import warn_experimental as _warn_experimental  # noqa: E402

from .factory import FactoryError, FieldPredictor, StudyResult, SurrogateFactory  # noqa: E402

_warn_experimental(__name__)
