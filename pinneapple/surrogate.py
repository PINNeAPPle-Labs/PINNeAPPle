"""High-level workflow entry points; existing backends remain authoritative."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path


def pipeline(config):
    """Construct the existing surrogate pipeline without running a solver."""
    from pinneapple_pipeline import SurrogatePipeline
    if isinstance(config, Mapping):
        return SurrogatePipeline.from_config(dict(config))
    if isinstance(config, (str, Path)):
        return SurrogatePipeline.from_yaml(config)
    return SurrogatePipeline.from_config(config)


def fit(config, *, architecture=None, workflow=None, seed=0, budget_seconds=60.):
    """Run a configured surrogate workflow, optionally overriding its family.

    External datasets must already satisfy the existing pipeline file contract.
    Verification and rejection policy are owned by SurrogatePipeline.
    """
    from .case_dataset import CaseDataset
    if isinstance(config, CaseDataset):
        if workflow is None or architecture is None:
            raise ValueError("Case datasets require workflow settings and architecture")
        from .case_workflow import CaseWorkflow
        runner = CaseWorkflow(**workflow) if isinstance(workflow, Mapping) else workflow
        return runner.fit(config, architecture=architecture, seed=seed, budget_seconds=budget_seconds)
    if workflow is not None:
        raise ValueError("workflow is only supported for case datasets")
    if architecture is not None:
        if not isinstance(config, Mapping):
            raise TypeError("Architecture overrides require a mapping configuration")
        config = dict(config)
        config["architecture"] = {
            **dict(config.get("architecture", {})), "family": architecture
        }
    return pipeline(config).run()


def benchmark(config, *, architectures, workflow=None, seeds=(0, 1, 2), budget_seconds=60., verification_cases=None, required_gates=("accuracy", "boundary", "residual"), verification_options=None):
    """Run the existing candidate selection backend with explicit candidates."""
    if isinstance(architectures, str):
        raise TypeError("Pass a sequence of architecture names")
    candidates = tuple(architectures)
    if not candidates or len(set(candidates)) != len(candidates):
        raise ValueError("Provide distinct architecture names")
    from .case_dataset import CaseDataset
    if isinstance(config, CaseDataset):
        if workflow is None:
            raise ValueError("Case datasets require workflow settings")
        from .case_workflow import CaseWorkflow
        runner = CaseWorkflow(**workflow) if isinstance(workflow, Mapping) else workflow
        return runner.benchmark(config, architectures=candidates, seeds=seeds,
                                budget_seconds=budget_seconds, verification_cases=verification_cases,
                                required_gates=required_gates, verification_options=verification_options)
    if workflow is not None or verification_cases is not None:
        raise ValueError("Case workflow options require a case dataset")
    if not isinstance(config, Mapping):
        raise TypeError("Benchmark requires a mapping configuration")
    config = dict(config)
    config["architecture"] = {
        **dict(config.get("architecture", {})),
        "family": "auto", "candidates": candidates,
    }
    return pipeline(config).run()


def load(destination, *, device="cpu", raw=False):
    """Restore an inference handle; raw=True returns network, normalizer, metadata."""
    from .surrogate_artifacts import load_spatial, LoadedSpatialModel
    network, normalizer, metadata = load_spatial(destination, device=device)
    if raw:
        return network, normalizer, metadata
    return LoadedSpatialModel(network, normalizer, metadata, device)


def uncertainty(models, inputs, **kwargs):
    """Estimate uncalibrated ensemble disagreement in physical output units."""
    from .surrogate_uncertainty import ensemble_predict
    return ensemble_predict(models, inputs, **kwargs)


def calibrate(records, *, training_geometry_ids, alpha=0.1):
    from .case_conformal import calibrate as calibrate_fields
    return calibrate_fields(records, training_geometry_ids=training_geometry_ids, alpha=alpha)


def demo(problem="heat_transfer", **kwargs):
    """Run a reproducible analytical surrogate demonstration."""
    from .surrogate_demo import demo as run_demo
    return run_demo(problem, **kwargs)


def experiment(data, **kwargs):
    """Compare architectures on explicitly configured user case datasets."""
    from .surrogate_experiment import run
    return run(data, **kwargs)
