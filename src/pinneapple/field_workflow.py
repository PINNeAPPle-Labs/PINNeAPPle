"""Generic FieldDataset orchestration behind pp.surrogate.fit/benchmark."""
from __future__ import annotations

import numpy as np


def _dimensions(data):
    data.validate_grouped_splits()
    first = data.samples[0]
    return int(np.asarray(first.values).shape[-1]), (
        0 if first.extra is None else int(np.asarray(first.extra).shape[-1])
    )


def fit_field_dataset(data, *, architecture, workflow, seed, budget_seconds):
    """Use the registered Surrogate handle and Arena's existing masked trainer."""
    import torch
    from pinneapple_arena.fieldbench import train_field_model
    from pinneapple_neural.surrogate_interface import Representation, Surrogate

    channels, extra = _dimensions(data)
    options = dict(workflow or {})
    model_options = dict(options.pop("model_options", {}))
    fields = tuple(data.samples[0].meta.get("fields", ()))
    if any(sample.parts is not None or sample.part_ids is not None or sample.thickness is not None
           for sample in data.samples):
        raise ValueError("Place explicit conditioning in extra; this registry workflow does not consume part/thickness channels")
    # Only models with the explicit batched 3D set-to-set registry contract.
    from pinneapple_neural.architectures.registry import ModelRegistry

    if ModelRegistry.spec(architecture).input_kind != "point_cloud_3d":
        raise ValueError("FieldDataset fit needs a registered batched 3D set-to-set architecture")
    for name, expected in (("extra_dim", extra), ("out_dim", channels)):
        if name in model_options and model_options[name] != expected:
            raise ValueError(f"{name} conflicts with the dataset")
        model_options[name] = expected
    torch.manual_seed(int(seed))
    handle = Surrogate.build(architecture, representation=Representation("3d", "point_cloud", fields),
                             **model_options)
    if options.get("epochs", 30) < 1 or "uses_parts" in options or "uses_extra" in options:
        raise ValueError("positive epochs required; conditioning flags are determined by the dataset")
    history = train_field_model(handle.model, data, train_ids=data.splits["train"], val_ids=data.splits["val"],
                                seed=seed, budget_seconds=budget_seconds, uses_parts=False,
                                uses_extra=extra > 0, **options)
    handle.training_history = history
    handle.field_metadata = {k: data.samples[0].meta[k] for k in ("fields", "units", "extra_channels")
                             if k in data.samples[0].meta}
    return handle


def benchmark_field_dataset(data, *, architectures, workflow, seeds, budget_seconds):
    """Use the same Arena model rows, trainer and score contract for every geometry."""
    from pinneapple_arena.fieldbench import resolve_architectures, run_benchmark

    channels, extra = _dimensions(data)
    options = dict(workflow or {})
    scale = options.pop("scale", "small")
    specs = resolve_architectures(architectures, in_dim=3, out_dim=channels, extra_dim=extra, scale=scale)
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("unique nonempty seeds required")
    return {"dataset": data.name, "runs": {
        int(seed): run_benchmark(specs, data, seed=seed, budget_seconds=budget_seconds, **options)
        for seed in seeds
    }, "verification_status": "NOT_EVALUATED"}
