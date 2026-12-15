from __future__ import annotations

from . import backends, bundle, io, runner, tasks
from .api import Arena, ArenaCompareResult, ArenaResult
from .report import BenchmarkReport, ModelRunResult
from .runner.run_arena_yaml import run_arena_experiment

try:
    from .physics_pipeline import PhysicsBenchmarkSpec, PhysicsPipeline
except Exception:
    pass

try:
    from .timeseries_pipeline import TimeSeriesBenchmarkSpec
except Exception:
    pass

try:
    from .runner.run_pipeline import run_full_pipeline
except Exception:
    pass
# Benchmark suite
from .benchmark import (
    DEFAULT_MODELS,
    BenchmarkConfig,
    BenchmarkResult,
    BenchmarkTaskBase,
    ModelSpec,
    PINNArenaBenchmark,
)
from .registry import (
    BACKEND_REGISTRY,
    TASK_REGISTRY,
    get_backend,
    get_task,
    list_backends,
    list_tasks,
    register_backend,
    register_task,
)

# Transfer learning benchmark
try:
    from .transfer_benchmark import (
        TransferBenchmarkConfig,
        TransferBenchmarkPipeline,
        TransferBenchmarkResult,
        TransferScenario,
    )
except Exception:
    pass

# Meta-learning benchmark
try:
    from .meta_benchmark import (
        MetaBenchmarkConfig,
        MetaBenchmarkFamily,
        MetaBenchmarkPipeline,
        MetaBenchmarkResult,
    )
except Exception:
    pass

__all__ = [
    # Pipelines
    "PhysicsPipeline",
    "PhysicsBenchmarkSpec",   # backward-compatible alias
    "TimeSeriesBenchmarkSpec",
    "BenchmarkReport",
    "ModelRunResult",
    # Existing
    "Arena",
    "ArenaResult",
    "ArenaCompareResult",
    "io",
    "bundle",
    "tasks",
    "backends",
    "runner",
    "TASK_REGISTRY",
    "BACKEND_REGISTRY",
    "register_task",
    "register_backend",
    "get_task",
    "get_backend",
    "list_tasks",
    "list_backends",
    "run_arena_experiment",
    "run_full_pipeline",
    # Benchmark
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
]