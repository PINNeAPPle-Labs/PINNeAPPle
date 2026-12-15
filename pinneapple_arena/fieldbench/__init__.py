"""Benchmark of field surrogates over many geometries (surface pressure over a car body, displacement over a crash
structure): containers, metrics with bootstrap intervals, the paired significance tests, one trainer for every row,
and the leaderboard.

Three layers, on purpose:

* the **benchmark** — containers, metrics, the trainer, the leaderboard of one seed (this module's original half);
* the **open dataset** — ``OpenDatasetSpec``: somebody else's simulations described by a ``dataset.json`` instead of
  by a module, with the units, the design vector and the split written down and checked (:mod:`.dataset`), and an
  optional DXF per geometry whose shape descriptor becomes further design channels (:mod:`.geometry`);
* the **experiment** — ``run_experiment``: several architectures, equal wall-clock budget, repeated seeds, and the run
  filed on disk as config + metrics + leaderboard + report (:mod:`.experiment`), with the architecture table of
  :mod:`.library`, which bridges the reference operator framework instead of reimplementing it (:mod:`.external`);
* the **corpus** — ``build_physics_family``: three physics families whose ground truth is a closed-form solution,
  generated here so a study needs no solver and no download (:mod:`.physics_corpus`).

    from pinneapple_arena.fieldbench import (FieldSample, FieldDataset, normalize_geometry, subsample_nodes,
                                             run_benchmark, build_model_specs, write_report,
                                             OpenDatasetSpec, OpenDatasetError,
                                             ExperimentSettings, run_experiment, catalog_architectures)

Command line: ``python -m pinneapple_arena.fieldbench architectures | validate DATASET | run DATASET``.
"""
from .dataset import OpenDatasetError, OpenDatasetSpec
from .experiment import ExperimentSettings, aggregate, run_experiment
from .geometry import Outline, UnsupportedDxf, boundary_points, read_outline, shape_descriptor
from .library import catalog as catalog_architectures
from .library import resolve as resolve_architectures
from .metrics import (
                      ModelScore,
                      PatchwiseProtocol,
                      bootstrap_ci,
                      error_percentiles,
                      extreme_errors,
                      extreme_of_field,
                      leaderboard,
                      mean_relative_l2,
                      model_cost,
                      paired_bootstrap,
                      pooled_r2,
                      relative_l2_per_geometry,
                      score_model,
)
from .models import OperatorSetAdapter, available_models, build_model_specs
from .physics_corpus import FAMILIES as PHYSICS_FAMILIES
from .physics_corpus import build_family as build_physics_family
from .physics_corpus import evaluate_on_grid as evaluate_physics_on_grid
from .presets import PRESETS, BenchmarkPreset
from .presets import describe as describe_benchmarks
from .presets import preset as benchmark_preset
from .protocol import (
                      FieldDataset,
                      FieldSample,
                      normalize_geometry,
                      run_benchmark,
                      subsample_nodes,
                      write_report,
)
from .trainer import collate_samples, predict_field_model, train_field_model

__all__ = ["FieldSample", "FieldDataset", "normalize_geometry", "subsample_nodes", "run_benchmark", "write_report",
           "train_field_model", "predict_field_model", "collate_samples",
           "build_model_specs", "available_models", "OperatorSetAdapter",
           "relative_l2_per_geometry", "mean_relative_l2", "pooled_r2", "error_percentiles",
           "extreme_of_field", "extreme_errors", "bootstrap_ci",
           "paired_bootstrap", "model_cost", "leaderboard", "score_model", "ModelScore", "PatchwiseProtocol",
           "OpenDatasetSpec", "OpenDatasetError", "ExperimentSettings", "run_experiment", "aggregate",
           "catalog_architectures", "resolve_architectures",
           "PHYSICS_FAMILIES", "build_physics_family", "evaluate_physics_on_grid",
           "read_outline", "shape_descriptor", "boundary_points", "Outline", "UnsupportedDxf",
           "BenchmarkPreset", "PRESETS", "benchmark_preset", "describe_benchmarks"]
