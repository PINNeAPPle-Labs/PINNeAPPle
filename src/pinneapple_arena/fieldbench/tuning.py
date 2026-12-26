"""FieldBench adapter for the shared AutoSurrogate campaign, not another trainer."""
from __future__ import annotations

import math
from numbers import Rational, Real

import numpy as np

from pinneapple_data.geometry_identity import GeometryIdentity
from pinneapple_neural.auto_surrogate import Budget, CandidateRejected, _campaign, _proposal_source

# Small first row = existing default, then architecture-conditional grids.
FIELD_SPACE = {
    "serialized_point_regressor": ({}, {"width": 32, "depth": 2, "heads": 4, "patch_size": 32},
                                   {"width": 128, "depth": 4, "heads": 8, "patch_size": 64}),
    "pointnet": ({}, {"dim": 64, "depth": 2, "dropout": 0.0}, {"dim": 256, "depth": 4, "dropout": 0.1}),
    "pointnet_wide": ({}, {"dim": 256, "depth": 4, "dropout": 0.1}, {"dim": 512, "depth": 5, "dropout": 0.2}),
    "transolver": ({}, {"dim": 64, "depth": 3, "heads": 4, "slices": 16},
                   {"dim": 256, "depth": 6, "heads": 8, "slices": 48}),
    "transolver_lite": ({}, {"d_model": 32, "n_slices": 8}, {"d_model": 128, "n_slices": 16}),
    "geo_transolver": ({}, {"dim": 64, "depth": 3, "heads": 4, "slices": 16},
                       {"dim": 256, "depth": 6, "heads": 8, "slices": 48}),
    "edgeconv": ({}, {"dim": 128, "k": 8, "blocks": 2}, {"dim": 256, "k": 16, "blocks": 4}),
    "geotokens": ({}, {"dim": 64, "blocks": 2, "latent_tokens": 64, "sample_points": 256},
                  {"dim": 128, "blocks": 4, "latent_tokens": 128, "sample_points": 512}),
    "geotokens_tuned": ({}, {"dim": 64, "blocks": 1}, {"dim": 128, "blocks": 2}),
    "fno": ({}, {"width": 64, "modes": 12, "layers": 3}, {"width": 128, "modes": 32, "layers": 5}),
    "gno": ({}, {"basis_dim": 32}, {"basis_dim": 128}),
    "deeponet": ({}, {"hidden": 64, "depth": 2, "modes": 32}, {"hidden": 256, "depth": 4, "modes": 128}),
    "part_pointnet": ({}, {"dim": 128}, {"dim": 512}),
    "crash_solver": ({}, {"hidden": 64, "local_slices": 16, "global_layers": 1},
                     {"hidden": 128, "local_slices": 48, "global_layers": 3}),
}
TRAINING_SPACE = {"lr": [1e-3, 3e-4, 3e-3], "weight_decay": [1e-5, 0.0, 1e-4],
                  "batch_size": [1], "grad_clip": [1.0, 0.5]}
DEFAULT_ARCHITECTURES = ("pointnet", "transolver", "geo_transolver", "edgeconv", "geotokens", "deeponet", "fno")


def validate_splits(dataset, *, split_by="geometry"):
    """Audit IDs, explicit geometry groups and identical clouds (order independent).

    Case-only mode is an explicit, less stringent fixed-geometry interpolation
    protocol, never a claim of generalization to unseen geometries.
    """
    if split_by not in ("geometry", "case"):
        raise ValueError("split_by must be geometry or case")
    ids = [s.id for s in dataset.samples]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate sample IDs in dataset")
    if set(dataset.splits) != {"train", "val", "test"}:
        raise ValueError("expected exactly train/val/test splits")
    if not ids:
        raise ValueError("empty field dataset")
    contract = {k: dataset.samples[0].meta.get(k) for k in ("fields", "units", "extra_channels")}
    if any(s.meta.get(k) != v for s in dataset.samples for k, v in contract.items()):
        raise ValueError("field names, units and conditioning channels must agree across cases")
    seen_ids, seen_groups = {}, {}
    for split in ("train", "val", "test"):
        members = dataset.splits.get(split, [])
        if not members:
            raise ValueError(f"nonempty {split} split required")
        for ident in members:
            if ident not in dataset._by_id or ident in seen_ids:
                raise ValueError(f"unknown or overlapping sample ID {ident!r}")
            seen_ids[ident] = split
            if split_by == "geometry":
                sample = dataset[ident]
                pts = np.asarray(sample.points, dtype=float)
                if pts.ndim != 2 or pts.shape[1] != 3 or not pts.size or not np.isfinite(pts).all():
                    raise ValueError(f"invalid geometry {ident!r}")
                pts = np.round(pts, 9)
                pts = pts[np.lexsort(pts.T[::-1])]
                keys = [("digest", GeometryIdentity.from_points(pts, name=ident).digest)]
                if sample.meta.get("geometry_id") is not None:
                    keys.append(("group", str(sample.meta["geometry_id"])))
                for key in keys:
                    if key in seen_groups and seen_groups[key] != split:
                        raise ValueError(f"geometry leakage across splits at sample {ident!r}")
                    seen_groups[key] = split
    if set(seen_ids) != set(ids):
        raise ValueError("splits must cover every case exactly once")
    return {"split_by": split_by, "sizes": {k: len(dataset.splits[k]) for k in ("train", "val", "test")},
            "geometry_audit": "group IDs when supplied and rounded point-cloud fingerprints"
            if split_by == "geometry" else "case IDs only; no unseen-geometry claim"}


def _train_scale(dataset, ids):
    # Sum per channel in physical units, using training cases only.
    means, squares = [], []
    for i in ids:
        a = np.asarray(dataset[i].values, dtype=np.float64)
        flat = a.reshape(-1, a.shape[-1])
        if not flat.size or not np.isfinite(flat).all():
            raise ValueError(f"empty or non-finite training target {i!r}")
        means.append(flat.mean(axis=0))
        squares.append(np.mean(flat ** 2, axis=0))
    scale = np.sqrt(np.mean(squares, axis=0))
    return np.mean(means, axis=0), np.where(scale > 0, scale, 1.0)


def field_metrics(predictions, truths, scale):
    """Equal weight per geometry and channel, independent of field units."""
    from .metrics import mean_relative_l2

    per_case = []
    for p, t in zip(predictions, truths, strict=True):
        p, t = np.asarray(p, dtype=float), np.asarray(t, dtype=float)
        if t.shape[-1] == 1 and p.shape == t.shape[:-1]:
            p = p[..., None]
        if p.shape != t.shape or not np.isfinite(p).all() or not np.isfinite(t).all():
            raise ValueError("non-finite or shape-incompatible field prediction/reference")
        rmse = np.sqrt(np.mean((p - t).reshape(-1, t.shape[-1]) ** 2, axis=0))
        per_case.append(rmse / scale)
    scores = np.asarray(per_case)
    return {"normalized_rmse": float(scores.mean()), "per_channel": scores.mean(axis=0).tolist(),
            "worst_case": float(scores.mean(axis=1).max()),
            "relative_l2": mean_relative_l2(predictions, truths)}


def _required_checks(required):
    if isinstance(required, str):
        raise TypeError("required_checks must be a sequence of check names")
    required = tuple(required)
    if (any(not isinstance(name, str) or not name for name in required)
            or len(set(required)) != len(required)):
        raise ValueError("required check names must be nonempty and distinct")
    return required


def _finite_real(value):
    # bool is an int in Python, but neither boolean type is a measurement.
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        return False
    if isinstance(value, Rational):
        return True
    if isinstance(value, np.floating):
        return bool(np.isfinite(value))
    return math.isfinite(value)


def _gate_evidence(value, required=()):
    """Convert the existing CheckReport into a strict gate decision.

    Legacy boolean hooks remain supported but cannot attest named checks.
    CheckReport.status alone is insufficient: a report containing PASS and
    NOT_RUN can have aggregate PASS. Require all supplied checks to pass,
    finite real measured values and supplied thresholds, unique names and all explicitly required checks.
    """
    from pinneapple_veriphysics.check_record import CheckReport
    from pinneapple_veriphysics.findings import PASS

    if type(value) is bool:
        passed = value and not required
        return {"passed": passed, "kind": "boolean_hook",
                "qualification": "NOT_ASSESSED", "required": list(required),
                "missing": list(required)}
    if not isinstance(value, CheckReport):
        raise TypeError("gate must return bool or VeriPhysics CheckReport")
    names = [record.name for record in value.results]
    missing = sorted(set(required) - set(names))
    invalid = [record.name for record in value.results
               if record.status != PASS or not _finite_real(record.value)
               or (record.threshold is not None and not _finite_real(record.threshold))]
    passed = bool(names and len(set(names)) == len(names) and not missing and not invalid)
    return {"passed": passed, "kind": "CheckReport", "required": list(required),
            "missing": missing, "invalid": invalid, "duplicate_names": len(set(names)) != len(names),
            "report": value.to_dict(), "qualification": "NOT_ASSESSED"}


def search_fields(source, *, budget=None, architectures=None, space=None, training_space=None,
                  seed=0, seeds=None, device=None, metric="normalized_rmse", split_by="geometry",
                  scale="small", validation_gate=None, required_checks=()):
    """Use the existing Arena model rows, trainer and metrics; never train on test."""
    import torch

    from .experiment import _dataset_of
    from .library import resolve
    from .protocol import FieldDataset
    from .trainer import predict_field_model, train_field_model

    if metric not in ("normalized_rmse", "relative_l2"):
        raise ValueError("metric must be normalized_rmse or relative_l2")
    required_checks = _required_checks(required_checks)
    if required_checks and validation_gate is None:
        raise ValueError("required_checks need a validation_gate returning CheckReport")
    budget = budget or Budget(max_trials=24, lr=1e-3, rungs=(10, 40, 100))
    original, manifest = _dataset_of(source)
    audit = validate_splits(original, split_by=split_by)
    tr, va = list(original.splits["train"]), list(original.splits["val"])
    # Do not pass test samples to either the trainers or the validation hook.
    data = FieldDataset(original.name, [original[i] for i in tr + va],
                        {"train": tr, "val": va}, normalized=original.normalized)
    validation = FieldDataset(original.name + "/validation", [data[i] for i in va], {"val": va},
                              normalized=data.normalized)
    first = data[tr[0]]
    extra_dim = 0 if first.extra is None else int(np.asarray(first.extra).shape[-1])
    out_dim = int(np.asarray(first.values).shape[-1])
    n_parts = max([8] + [int(np.max(s.parts)) + 1 for s in (data[i] for i in tr) if s.parts is not None])
    build_args = dict(in_dim=3, out_dim=out_dim, extra_dim=extra_dim, transient=first.transient,
                      n_frames=first.values.shape[0] if first.transient else 1,
                      n_parts=n_parts, scale=scale)
    if isinstance(architectures, str):
        raise TypeError("architectures must be a sequence of names")
    names = list(DEFAULT_ARCHITECTURES if architectures is None else architectures)
    specs = resolve(names, **build_args)
    sources = {s["name"]: s.get("source") for s in specs}
    spaces = dict(FIELD_SPACE if space is None else space)
    training_space = TRAINING_SPACE if training_space is None else training_space
    allowed = {"lr", "weight_decay", "batch_size", "grad_clip", "patience", "standardize"}
    if set(training_space) - allowed:
        raise ValueError(f"unsupported FieldBench training settings: {sorted(set(training_space) - allowed)}")
    mean, target_scale = _train_scale(data, tr)
    truths = [data[i].target() for i in va]
    baseline = field_metrics([np.broadcast_to(mean, t.shape) for t in truths], truths, target_scale)
    ragged = len({s.n_points for s in data.samples}) > 1

    def evaluate(name, settings, training, epochs, run_seed, remaining):
        if settings and sources[name] != "pinneapple":
            raise ValueError("external row has no native constructor overrides")
        config = {"lr": budget.lr, "batch_size": 1, **training}
        batch = config["batch_size"]
        if type(batch) is not int or batch < 1:
            raise ValueError("batch_size must be a positive integer")
        if ragged and batch > 1:
            raise ValueError("ragged clouds require batch_size=1 until all rows honor padding masks")
        if not math.isfinite(config["lr"]) or config["lr"] <= 0:
            raise ValueError("lr must be finite and positive")
        spec = resolve([name], model_options={name: settings}, **build_args)[0]
        torch.manual_seed(run_seed)
        model = spec["build"]()
        flags = {"uses_parts": bool(spec.get("uses_parts", True)), "uses_extra": bool(spec.get("uses_extra", True))}
        hist = train_field_model(model, data, train_ids=tr, val_ids=va, epochs=epochs,
                                 seed=run_seed, budget_seconds=remaining, device=device, **config, **flags)
        preds = predict_field_model(model, data, va, device=hist["device"], batch_size=1, **flags)
        scores = field_metrics(preds, truths, target_scale)
        info = {**scores, **flags, "source": sources[name], "params_m": hist["params_m"],
                "epochs_run": hist["epochs_run"], "budget_hit": hist["budget_hit"],
                "latency_ms": hist["latency_ms"], "train_seconds": hist["train_seconds"]}
        if validation_gate is not None:
            evidence = _gate_evidence(validation_gate(validation, preds), required_checks)
            info["validation_gate"] = evidence
            if not evidence["passed"]:
                raise CandidateRejected("validation physics gate rejected the candidate", info)
        model.to("cpu")
        return scores[metric], model, hist["history"]["val"], info

    return _campaign(_proposal_source(names, spaces, training_space, seed=seed,
                                      defaults=lambda _: ({},), budget=budget),
                     evaluate, budget=budget, seeds=(seed,) if seeds is None else seeds, rejected={},
                     metadata={"backend": "fieldbench", "dataset": manifest, "split_audit": audit, "metric": metric,
                               "split_ids": {k: list(original.splits[k]) for k in ("train", "val", "test")},
                               "baseline_train_mean": baseline, "training_channel_scale": target_scale.tolist(),
                               "physics_gate_requested": validation_gate is not None, "required_validation_checks": list(required_checks),
                               "qualification": "NOT_ASSESSED",
                               "test_evaluated": False, "build_args": build_args})


def evaluate_fields(result, source, *, device="cpu", verification_gate=None, required_checks=()):
    """Score the first declared seed of the frozen winning configuration on test.

    Repeat calls are useful for reproducibility; do not feed the scores back
    into search. The selection statistic remains the validation seed mean.
    """
    from .experiment import _dataset_of
    from .protocol import FieldDataset
    from .trainer import predict_field_model

    required_checks = _required_checks(required_checks)
    if required_checks and verification_gate is None:
        raise ValueError("required_checks need a verification_gate returning CheckReport")
    data, manifest = _dataset_of(source)
    validate_splits(data, split_by=result.metadata["split_audit"]["split_by"])
    if any(list(data.splits[k]) != ids for k, ids in result.metadata["split_ids"].items()):
        raise ValueError("evaluation split differs from the campaign's frozen split")
    expected = result.metadata["dataset"].get("fingerprint")
    if expected is not None and manifest.get("fingerprint") != expected:
        raise ValueError("evaluation dataset fingerprint differs from campaign")
    flags = {k: result.best.details[0][k] for k in ("uses_parts", "uses_extra")}
    ids = data.splits["test"]
    predictions = predict_field_model(result.best_model, data, ids, device=device, batch_size=1, **flags)
    scale = np.asarray(result.metadata["training_channel_scale"])
    metrics = field_metrics(predictions, [data[i].target() for i in ids], scale)
    evaluation = {**metrics, "split": "test", "architecture": result.best.architecture,
                  "seed": result.best.seeds[0], "n_cases": len(ids), "qualification": "NOT_ASSESSED",
                  "verification_status": "NOT_ASSESSED", "selection_metric": result.metadata["metric"]}
    if verification_gate is not None:
        test = FieldDataset(data.name + "/test", [data[i] for i in ids], {"test": list(ids)},
                            normalized=data.normalized)
        evidence = _gate_evidence(verification_gate(test, predictions), required_checks)
        evaluation["verification_gate"] = evidence
        # A boolean cannot establish physical evidence. A complete CheckReport
        # may establish that the requested checks passed, NOT industrial qualification.
        evaluation["verification_status"] = (
            "REJECTED" if not evidence["passed"]
            else "CHECKS_PASSED" if evidence["kind"] == "CheckReport"
            else "NOT_ASSESSED")
    return evaluation
