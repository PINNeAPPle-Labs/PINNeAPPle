"""Fault injection: measure how often each validation check catches known model and data defects (#697), and the
physics-residual screen that keeps poisoned samples out of training (#640).

A "pass" from a check carries no stated power until the check has been run against defects of known size. This
package injects a library of controlled faults into correct cases of problems with a verified reference solver and
records every check's response::

    from pinneapple_analysis.validation.fault_injection import run_fault_injection
    rep = run_fault_injection("darcy_2d", n_cases=50)
    print(rep.to_markdown())            # detection matrix, false alarms, minimal detectable magnitudes
    assert rep.passed                   # every fault caught at its documented magnitude, <= 1 % false alarms

and the screen that the same checks build on top of::

    from pinneapple_analysis.validation.fault_injection import screen_dataset, poison_dataset, verify_screening
    poisoned, mask = poison_dataset("darcy_2d", ds, "scaled_fields", 0.05)
    record = screen_dataset("darcy_2d", poisoned, reference=clean_cases, alpha=0.01)
    verify_screening(record.sign(key), key, manifest=dataset_manifest(clean_ds))   # bound to one snapshot

Modules: :mod:`.problems` (Darcy 2-D, Burgers 1-D and heat 2-D cases from verified solvers), :mod:`.checks` (the
checks under test, as ``physics_audit.monitor.ValidityCheck``), :mod:`.faults` (the fault library), :mod:`.matrix`
(the detection matrix and its report), :mod:`.screening` (per-sample physics score, quarantine and signed record)
and :mod:`.screening_bench` (the poisoning measurement). The adversarial arena
(:mod:`pinneapple_analysis.validation.arena`) is built on these.
"""
from __future__ import annotations

from .checks import check_library, dataset_checks, default_checks, flags, score
from .faults import DATA_FAULTS, MODEL_FAULTS, Fault, data_faults, get_fault, model_faults
from .matrix import DetectionMatrix, FaultInjectionReport, auc, run_fault_injection
from .problems import (
           PROBLEMS,
           BenchmarkProblem,
           BurgersProblem,
           Case,
           DarcyProblem,
           Dataset,
           HeatProblem,
           get_problem,
)
from .screening import (
           PHYSICS_KINDS,
           POISONING_MODES,
           DataOnlyDetector,
           ScreeningError,
           ScreeningRecord,
           calibrate,
           dataset_manifest,
           physics_checks,
           physics_score,
           physics_scores,
           poison_dataset,
           screen_dataset,
           verify_screening,
)
from .screening_bench import BenchRow, ScreeningBenchmark, run_screening_benchmark, surrogate_error

__all__ = ["run_fault_injection", "DetectionMatrix", "FaultInjectionReport", "auc", "Fault", "MODEL_FAULTS",
           "DATA_FAULTS", "model_faults", "data_faults", "get_fault", "check_library", "default_checks",
           "dataset_checks", "score", "flags", "Case", "Dataset", "BenchmarkProblem", "DarcyProblem",
           "BurgersProblem", "HeatProblem", "PROBLEMS", "get_problem",
           # the physics-residual screen (#640)
           "physics_checks", "physics_score", "physics_scores", "PHYSICS_KINDS", "DataOnlyDetector", "calibrate",
           "screen_dataset", "ScreeningRecord", "ScreeningError", "dataset_manifest", "verify_screening",
           "poison_dataset", "POISONING_MODES",
           # the poisoning measurement
           "surrogate_error", "run_screening_benchmark", "ScreeningBenchmark", "BenchRow"]
