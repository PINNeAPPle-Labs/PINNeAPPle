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


def fit(config, *, architecture=None, workflow=None, seed=0, budget_seconds=60.0):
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
        return runner.fit(
            config, architecture=architecture, seed=seed, budget_seconds=budget_seconds
        )
    if not isinstance(config, (Mapping, str, Path)):
        from pinneapple_arena.fieldbench import FieldDataset

        if isinstance(config, FieldDataset):
            if architecture is None:
                raise ValueError("FieldDataset requires an explicit registered architecture")
            from .field_workflow import fit_field_dataset

            return fit_field_dataset(config, architecture=architecture, workflow=workflow,
                                     seed=seed, budget_seconds=budget_seconds)
    if workflow is not None:
        raise ValueError("workflow is only supported for case or field datasets")
    if architecture is not None:
        if not isinstance(config, Mapping):
            raise TypeError("Architecture overrides require a mapping configuration")
        config = dict(config)
        config["architecture"] = {**dict(config.get("architecture", {})), "family": architecture}
    return pipeline(config).run()


def benchmark(
    config,
    *,
    architectures,
    workflow=None,
    seeds=(0, 1, 2),
    budget_seconds=60.0,
    verification_cases=None,
    required_gates=("accuracy", "boundary", "residual"),
    verification_options=None,
):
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
        return runner.benchmark(
            config,
            architectures=candidates,
            seeds=seeds,
            budget_seconds=budget_seconds,
            verification_cases=verification_cases,
            required_gates=required_gates,
            verification_options=verification_options,
        )
    if not isinstance(config, (Mapping, str, Path)):
        from pinneapple_arena.fieldbench import FieldDataset, OpenDatasetSpec

        if isinstance(config, (FieldDataset, OpenDatasetSpec)):
            if verification_cases is not None or verification_options is not None:
                raise ValueError("use workflow.validation_gate for FieldDataset validation")
            options = dict(workflow or {})
            epochs = options.pop("epochs", 60)
            training = options.pop("training_space", {})
            if any(len(v) != 1 for v in training.values()):
                raise ValueError("benchmark fixes training options; use auto for a grid")
            return auto(config, architectures=candidates, seeds=seeds,
                        budget=budget(len(candidates), budget_seconds, epochs, lr=1e-3),
                        space={name: ({},) for name in candidates}, training_space=training,
                        **options)
    if workflow is not None or verification_cases is not None:
        raise ValueError("Case workflow options require a case dataset")
    if not isinstance(config, Mapping):
        raise TypeError("Benchmark requires a mapping configuration")
    config = dict(config)
    config["architecture"] = {
        **dict(config.get("architecture", {})),
        "family": "auto",
        "candidates": candidates,
    }
    return pipeline(config).run()


def load(destination, *, device="cpu", raw=False):
    """Restore what was saved, whichever of the two artifacts it is; raw=True returns the network parts.

    Two things answer to this name and a reader should not have to know which one they wrote: the spatial inference
    package the pipeline writes (a directory holding ``manifest.json``) and the checkpoint ``Surrogate.save`` writes
    (a single file that carries its representation). The path decides — a file goes to the interface, a directory to
    the pipeline's loader.
    """
    from .surrogate_artifacts import LoadedSpatialModel, load_spatial

    if Path(destination).is_file():
        from pinneapple_neural.surrogate_interface import Surrogate

        return Surrogate.load(destination)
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


# -- one interface over every registered architecture -------------------------
# The six verbs (build, train, predict, evaluate, save, load, export) live in
# ``pinneapple_neural.surrogate_interface``; what this namespace adds is the refusal that has to come
# first -- a model whose declared geometry is not the data's is refused rather than fed a reshaped input.


def representation(dimensions, geometry, fields=()):
    """What the data is, in the terms a model's capability is written in."""
    from pinneapple_neural.surrogate_interface import Representation

    return Representation(dimensions=dimensions, geometry=geometry, fields=tuple(fields))


def compatible(name, representation):
    """Whether ``name`` can take this representation, and the sentence that says why not."""
    from pinneapple_neural.surrogate_interface import compatible as _compatible

    return _compatible(name, representation)


def alternatives(representation):
    """Registered architectures that do take this representation, so a refusal names a way forward."""
    from pinneapple_neural.surrogate_interface import alternatives as _alternatives

    return _alternatives(representation)


def build(name, *, representation, **kwargs):
    """Instantiate a registered architecture for this representation, or refuse with the reason."""
    from pinneapple_neural.surrogate_interface import Surrogate

    return Surrogate.build(name, representation=representation, **kwargs)


def restore(path):
    """Rebuild a saved surrogate, refusing a checkpoint that lost its representation."""
    from pinneapple_neural.surrogate_interface import Surrogate

    return Surrogate.load(path)


def audit():
    """Which registered architectures the interface actually reaches, measured by probing each one."""
    from pinneapple_neural.surrogate_interface import audit as _audit

    return _audit()


def probe(name):
    """Build one architecture and run a synthetic batch of its declared kind through it."""
    from pinneapple_neural.surrogate_interface import probe as _probe

    return _probe(name)


# -- choosing one automatically ----------------------------------------------
# The filter comes first, the test set is not an argument, and the winner is the best observed rather than the
# best: three things that make an automatic search honest, and the module does all three or it does not run.


def auto(representation, train=None, validate=None, *, budget=None, architectures=None, seed=0,
         seeds=None, space=None, training_space=None, model_kwargs=None, loss_fn=None,
         device=None, metric="normalized_rmse", split_by="geometry", scale="small",
         validation_gate=None, required_checks=(), arena_options=None):
    """One search entry point for registry batches, Arena field datasets and Arena PDE problems.

    Field datasets use the existing FieldBench trainer and metrics, and share
    the registry search scheduler. ArenaProblem reuses the NAS candidate
    space and Arena PINN trainer under the same scheduler.
    Test rows are not used by field search.
    """
    if train is None and validate is None:
        from pinneapple_arena.fieldbench import FieldDataset, OpenDatasetSpec
        if isinstance(representation, (FieldDataset, OpenDatasetSpec)):
            if model_kwargs is not None or loss_fn is not None or arena_options is not None:
                raise ValueError("FieldDataset uses space, training_space and validation_gate")
            from pinneapple_arena.fieldbench.tuning import search_fields

            return search_fields(representation, budget=budget, architectures=architectures, space=space,
                                 training_space=training_space, seed=seed, seeds=seeds, device=device,
                                 metric=metric, split_by=split_by, scale=scale, validation_gate=validation_gate,
                                 required_checks=required_checks)

        from pinneapple_arena.problems import ArenaProblem
        if isinstance(representation, ArenaProblem):
            from pinneapple_arena.nas import search_campaign

            if required_checks or any(x is not None for x in (space, model_kwargs, loss_fn, validation_gate)):
                raise ValueError("ArenaProblem uses arena_options.search_space and training_space")
            return search_campaign(representation, budget=budget, architectures=architectures,
                                   seed=seed, seeds=seeds, training_space=training_space,
                                   device=device or "cpu", **dict(arena_options or {}))
        raise TypeError("pass a FieldDataset, OpenDatasetSpec, ArenaProblem, or representation + train + validate")

    if train is None or validate is None:
        raise ValueError("registry search requires both train and validate")
    if required_checks or device is not None or validation_gate is not None or arena_options is not None:
        raise ValueError("registry search uses caller-prepared batches, loss_fn and model_kwargs")
    from pinneapple_neural.auto_surrogate import search

    return search(representation, train, validate, budget=budget, architectures=architectures,
                  seed=seed, seeds=seeds, space=space, training_space=training_space,
                  model_kwargs=model_kwargs, loss_fn=loss_fn)


def screen(representation, architectures=None):
    """The architectures that can take this representation, and the reason for each one that cannot."""
    from pinneapple_neural.auto_surrogate import screen as _screen

    return _screen(representation, architectures)


def budget(max_trials=8, max_seconds=None, epochs_per_trial=2, lr=1e-2, *, rungs=(), reduction_factor=3, sampler="grid"):
    """What a search is allowed to spend; whichever limit binds is reported in the result."""
    from pinneapple_neural.auto_surrogate import Budget

    return Budget(
        max_trials=max_trials, max_seconds=max_seconds, epochs_per_trial=epochs_per_trial, lr=lr,
        rungs=tuple(rungs), reduction_factor=reduction_factor, sampler=sampler,
    )
