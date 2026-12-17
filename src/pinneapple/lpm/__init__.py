"""High-level design-space LPM training, plus the original solver campaign schema.

Heavy training, solver and optional PhysicsNeMo imports stay behind the operations.
The neural LPM pipeline remains authoritative for data, split, fit, OOD and evidence.
"""
from __future__ import annotations

import json
from pathlib import Path

from .schema import Campaign, CampaignValidationError

__all__ = [
    "Campaign", "CampaignValidationError", "architectures", "families", "family",
    "problem", "case", "solver_adapter", "solver_templates", "devices", "generate_dataset", "fit", "train", "benchmark", "load", "card", "predict", "campaign",
]


def architectures():
    """List supported LPM backbones and whether their optional dependency is importable."""
    from pinneapple_neural.lpm import LPM_BACKBONES
    from pinneapple_neural.lpm_stages.training import availability

    external = availability()
    return {
        name: {
            "available": bool(external.get(name.removeprefix("physicsnemo_"))) if name.startswith("physicsnemo_")
            else True,
            "aliases": {"geotokens": ["smart"], "physicsnemo_domino": ["domino"],
                        "physicsnemo_geotransolver": ["geotransolver"]}.get(name, []),
            "requires": "PhysicsNeMo" if name.startswith("physicsnemo_") else None,
            "query": "surface" if name.startswith("physicsnemo_") else "independent point queries",
        }
        for name in LPM_BACKBONES
    }


def families():
    """Discover the registered 2-D/3-D design spaces, including their reference and parameter ranges."""
    from pinneapple_neural.lpm_families_3d import families_3d
    from pinneapple_neural.lpm_pipeline import families as registered

    return {name: model.describe() for name, model in {**registered(), **families_3d()}.items()}


def family(name):
    """Describe one registered family (parameters, field names/units, reference and limits)."""
    from pinneapple_neural.lpm_pipeline import _family_by_name

    return _family_by_name(name).describe()


def problem(name, **contract):
    """Define a portable custom field problem with bounds, units, scales and reference provenance."""
    from pinneapple_neural.lpm_pipeline import CustomProblem

    return CustomProblem(name, **contract)


def case(spec=None, *, points, normals, query=None, target=None, geometry=None, operating=None, geometry_id=None, provenance=None):
    """Supply physical-unit case data or inference inputs; use the same geometry_id for the same body.

    Pass the requested spec unchanged inside a simulator callback, or supply geometry, operating and
    an integer geometry_id when importing data. Queries default to the surface points.
    """
    from pinneapple_neural.lpm_pipeline import CaseData, DesignSpec

    if spec is None:
        if type(geometry_id) is not int or geometry_id < 0:
            raise ValueError("Specify a nonnegative integer geometry_id")
        spec = DesignSpec(dict(geometry or {}), dict(operating or {}), geometry_id)
    elif not isinstance(spec, DesignSpec) or any(x is not None for x in (geometry, operating, geometry_id)):
        raise ValueError("Pass a DesignSpec or its geometry/operating/geometry_id components")
    return CaseData(spec, points, normals, query, target, provenance)


def solver_templates():
    """List the native solver adapter templates (geometry and BC parameter names)."""
    from pinneapple_neural.lpm_case.adapter import templates

    return templates()


def solver_adapter(backend, *, problem, **options):
    """Build a simulator callback for a CustomProblem, using native case/mesh/solver stages."""
    if backend != "openfoam":
        raise ValueError("Currently only the openfoam solver adapter is implemented")
    from pinneapple_neural.lpm_case.adapter import OpenFOAMAdapter

    return OpenFOAMAdapter(problem=problem, **options)


def devices():
    """List PyTorch training devices. OpenFOAM GPU execution is configured separately."""
    import torch

    return {"cpu": True, "cuda": torch.cuda.is_available(),
            "cuda_devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "mps": torch.backends.mps.is_available()}


def _training_device(value, backbone):
    import torch

    if value is None or value == "auto":
        return ("cuda" if torch.cuda.is_available() else "mps"
                if backbone in ("mlp", "attention") and torch.backends.mps.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and (not torch.cuda.is_available() or
                                  (device.index is not None and device.index >= torch.cuda.device_count())):
        raise RuntimeError(f"Requested training device {device} is unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Requested MPS training device is unavailable")
    if device.type not in ("cpu", "cuda", "mps"):
        raise ValueError(f"Unsupported LPM training device: {device}")
    return str(device)


def generate_dataset(name, out_dir, **options):
    """Generate a native LPM dataset from a registered family, custom cases or a simulator."""
    from pinneapple_neural.lpm_pipeline import CustomProblem, _family_by_name
    from pinneapple_neural.lpm_pipeline import generate_dataset as generate
    from pinneapple_neural.lpm_stages.dataset import generate_custom_dataset

    if (Path(out_dir) / "manifest.json").exists():
        raise FileExistsError("Dataset manifest already exists; pass dataset= to fit or choose a new directory")
    if isinstance(name, CustomProblem):
        return generate_custom_dataset(name, out_dir, **options)
    return generate(_family_by_name(name), out_dir, **options)


def fit(name=None, *, dataset=None, out_dir, architecture="attention", n_geometries=32,
        conditions_per_geometry=3, epochs=400, seed=0, cases=None, simulate=None, **training):
    """Fit one LPM from a registered family, a custom problem or an existing dataset.

    For generated families the number of designs is geometries times conditions. Real-data
    families use their published cases/splits. Training/evidence options are passed to the
    native pipeline (e.g. width, lr, batch_designs, device, locked_fraction or resume).
    Reports are research evidence, not production approval. Existing dataset manifests are
    never overwritten here; use dataset= to reuse them, including when resuming training.
    """
    from pinneapple_neural.lpm import canonical_backbone
    from pinneapple_neural.lpm_pipeline import CustomProblem
    from pinneapple_neural.lpm_pipeline import train as fit_dataset

    if (name is None) == (dataset is None):
        raise ValueError("Pass a registered family name, a custom problem, or dataset=, not both")
    custom = isinstance(name, CustomProblem)
    if not custom and (cases is not None or simulate is not None):
        raise ValueError("cases= and simulate= require a custom problem, not a registered family or dataset")
    backbone = canonical_backbone(architecture)
    if "backbone" in training:
        raise TypeError("Use architecture= to select the LPM backbone")
    if backbone.startswith("physicsnemo_") and not architectures()[backbone]["available"]:
        raise ImportError(f"{backbone} requires a compatible optional PhysicsNeMo installation")
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    training["device"] = _training_device(training.get("device"), backbone)
    if custom and hasattr(simulate, "validate_architecture"):
        simulate.validate_architecture(backbone)
    out = Path(out_dir)
    if dataset is None:
        if min(n_geometries, conditions_per_geometry) < 1:
            raise ValueError("n_geometries and conditions_per_geometry must be positive")
        dataset = out / "dataset"
        generate_dataset(name, dataset, n_geometries=n_geometries,
                         conditions_per_geometry=conditions_per_geometry, seed=seed,
                         cache_local=backbone in ("mlp", "attention"),
                         progress_every_s=training.get("progress_every_s", 0.0),
                         **({"cases": cases, "simulate": simulate} if custom else {}))
        if custom:
            training["problem"] = name
    elif not (Path(dataset) / "manifest.json").is_file():
        raise FileNotFoundError(f"No native LPM dataset manifest in {dataset}")
    summary = fit_dataset(dataset, out, backbone=backbone, epochs=epochs, seed=seed, **training)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


train = fit


def benchmark(dataset, *, architectures, out_dir, **training):
    """Measure explicit candidates on the same native dataset and split, each in its own run.

    This uses equal epoch budgets, not equal wall time or parameter counts. It returns
    reports, not an automatic winner; do not choose a model using a locked test result.
    """
    from pinneapple_neural.lpm import canonical_backbone

    if isinstance(architectures, str):
        raise TypeError("Pass a sequence of architecture names")
    names = [canonical_backbone(name) for name in architectures]
    if not names or len(names) != len(set(names)):
        raise ValueError("Provide distinct LPM architectures (aliases refer to the same model)")
    return {
        name: fit(dataset=dataset, out_dir=Path(out_dir) / name, architecture=name, **training)
        for name in names
    }


def load(run, *, device=None):
    """Restore a trusted local training run together with its learned OOD state."""
    from pinneapple_neural.lpm_pipeline import load_model

    return load_model(run, device=device)


def card(run):
    """Read the native model card (reference, metrics, physics gates and trust limitations)."""
    return json.loads((Path(run) / "model" / "card.json").read_text(encoding="utf-8"))


def predict(run, *, device=None, case=None, **parameters):
    """Predict on a registered or custom field problem in physical units, with OOD, spread and trust status.

    Parameter names and units are those returned by family(). This is a research
    prediction, not a deployment authorization; independently check the reference and gates.
    """
    import numpy as np

    from pinneapple_hub.zoo._lpm import build_design
    from pinneapple_neural.lpm_pipeline import CaseData, CustomProblem, family_from_description

    report_card = card(run)
    fam = family_from_description(report_card["family"])
    if isinstance(fam, CustomProblem):
        if not isinstance(case, CaseData) or parameters:
            raise ValueError("Custom prediction requires case=pp.lpm.case(...) with geometry, normals and query")
        design = case.design(fam, inference=True)
    elif case is not None:
        raise ValueError("Registered family prediction uses named parameters, not case=")
    else:
        keys = set(fam.geometry_params) | set(fam.operating_params)
        if keys != set(parameters):
            raise ValueError(f"Missing parameters: {sorted(keys - set(parameters))}; "
                             f"unknown parameters: {sorted(set(parameters) - keys)}")
        if not np.isfinite([float(v) for v in parameters.values()]).all():
            raise ValueError("Design parameters must be finite")
        design = build_design(fam, parameters)
    report = load(run, device=device).predict(design)
    mean = report["mean"].detach().cpu().numpy() * fam.scales
    std = report["std"].detach().cpu().numpy() * fam.scales
    return {**report, "mean": mean, "std": std, "fields": list(fam.field_names),
            "units": list(fam.field_units), "points_m": design.query.numpy() * fam.characteristic_length_m,
            "trust": report_card["trust"], "within_tolerance": report_card["held_out"]["within_tolerance"]}


def campaign(config, out_dir, *, stage="all", resume=True):
    """Run the original OpenFOAM/CalculiX/FEniCS campaign (distinct from design-space fit)."""
    from .pipeline import orchestrate

    return orchestrate(config, out_dir, stage=stage, resume=resume)
