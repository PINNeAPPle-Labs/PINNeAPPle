"""Experimental structural surrogate facade, separate from pp.structure dynamics.

Reusable CAE types, static cases, training/benchmarking and field checks.
"""
from __future__ import annotations

from pinneapple_core.ontology import Material
from pinneapple_data.cae.model import CellBlock, Mesh
from pinneapple_data.structural_case import (
    EXTRA_CHANNELS,
    STRESS_COMPONENTS,
    StructuralCase,
    StructuralResult,
    check_splits,
)
from pinneapple_physics.solid.static_field_checks import validate_static

__all__ = ["Mesh", "CellBlock", "Material", "StructuralCase", "StructuralResult",
           "EXTRA_CHANNELS", "STRESS_COMPONENTS", "check_splits", "dataset", "model",
           "fit", "predict", "benchmark", "validate_static"]


def dataset(cases, results, splits, *, name="structural_static"):
    """Adapt cases to the existing Arena FieldDataset without including target-derived inputs."""
    from pinneapple_arena.fieldbench import FieldDataset, FieldSample

    cases = list(cases)
    check_splits(cases, splits)
    if set(results) != {case.id for case in cases}:
        raise ValueError("exactly one aligned reference result is required per case")
    samples = []
    for case in cases:
        result = results[case.id]
        case.check_result(result)
        samples.append(FieldSample(id=case.id, points=case.points, values=result.channels(),
                                   extra=case.features(), meta={"geometry_id": case.geometry_id,
                                                               "units": ["m"] * 3 + ["Pa"] * 6}))
    return FieldDataset(name, samples, {k: list(v) for k, v in splits.items()})


def model(**options):
    """Build the independent, randomly initialised PTv3-inspired backbone."""
    from pinneapple_neural.architectures.serialized_point import SerializedPointRegressor

    forbidden = {"extra_dim", "out_dim"} & options.keys()
    if forbidden:
        raise ValueError("structural channels are fixed; use the backbone directly for other fields")
    return SerializedPointRegressor(extra_dim=len(EXTRA_CHANNELS), out_dim=9, **options)


def fit(cases, results, splits, *, model_options=None, **training):
    """Train using Arena's masked field trainer and train-only standardisation."""
    import torch
    from pinneapple_arena.fieldbench import train_field_model

    data = dataset(cases, results, splits)
    torch.manual_seed(int(training.get("seed", 0)))
    net = model(**(model_options or {}))
    history = train_field_model(net, data, train_ids=data.splits["train"], val_ids=data.splits["val"],
                                uses_parts=False, uses_extra=True, **training)
    return net, history


def predict(net, case):
    """Return SI nodal physical fields, using the same training statistics.

    The trained model must carry the fieldbench statistics (or its explicit
    unstandardised setting). Never silently infer using a fresh/unrestored model.
    """
    import torch

    if not hasattr(net, "_pinneapple_standardize"):
        raise ValueError("model has no fieldbench training state; train it or restore its statistics")
    stats = net._pinneapple_standardize
    features = case.features()
    if stats and "extra_mean" in stats:
        features = (features - stats["extra_mean"]) / stats["extra_std"]
    parameter = next(net.parameters())
    x = torch.as_tensor(case.points[None], device=parameter.device, dtype=parameter.dtype)
    extra = torch.as_tensor(features[None], device=parameter.device, dtype=parameter.dtype)
    net.eval()
    with torch.no_grad():
        y = net(x, extra=extra)[0].cpu().numpy()
    if stats:
        y = y * stats["std"] + stats["mean"]
    return StructuralResult.from_channels(y)


def benchmark(cases, results, splits, *, tolerances, model_options=None, **training):
    """Same cases/splits and Arena budget for PTv3-inspired, PointNet, Transolver.

    Individual displacement/stress accuracy and physics checks are reported
    separately: a mixed-unit leaderboard alone cannot qualify a structural model.
    """
    from pinneapple_arena.fieldbench import build_model_specs, run_benchmark

    cases = list(cases)
    data = dataset(cases, results, splits)
    rows = [row for row in build_model_specs(out_dim=9, extra_dim=len(EXTRA_CHANNELS))
            if row["name"] in ("pointnet", "transolver")]
    rows.append({"name": "serialized_point_regressor", "family": "point",
                 "build": lambda: model(**(model_options or {})),
                 "uses_parts": False, "uses_extra": True,
                 "notes": "Independent PTv3-inspired, no pretrained weights; not an exact PTv3 reproduction"})
    report = run_benchmark(rows, data, **training)
    by_id = {case.id: case for case in cases}
    report["structural_checks"] = {
        name: {cid: validate_static(by_id[cid], StructuralResult.from_channels(y),
                                   reference=results[cid], **tolerances)
               for cid, y in zip(data.splits["test"], predictions, strict=True)}
        for name, predictions in report["predictions"].items()
    }
    return report
