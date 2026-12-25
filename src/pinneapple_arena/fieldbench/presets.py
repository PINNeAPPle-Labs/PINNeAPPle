"""FluidsBench as a preset of the experiment runner: which dataset, which split, and how a result is scored there.

The benchmark publishes, per dataset, a fixed scoring support (coordinates, weights, ground truth), the metric
definitions, a composite and a validator — and ``pinneapple_arena.fluidsbench`` already implements the participant's
half of that: read the contract, join predictions onto the support, apply the published reductions, write and check
the package. What was missing is the *front*: a person with a model should be able to say "score me on AirfRANS, full
split" and get the number the benchmark would print, without reading the JSON schemas first.

A preset is that sentence, written down:

    from pinneapple_arena.fieldbench.presets import PRESETS, preset, score_predictions

    preset("airfrans").splits                 # the split ids the contract publishes
    score_predictions(release, prediction, case_id="airfoil-0001", support_id="...")

The scoring itself is not reimplemented here — ``score_predictions`` calls ``map_to_support`` and ``score_support``
from ``pinneapple_arena.fluidsbench`` and returns what they return. What this module owns is the table below: which
datasets are open for submission, which splits each one publishes, and what a submission has to carry. Where the
data lives is the benchmark's business; the preset says where to put the checkout, and nothing here downloads
anything.

Statuses below are the ones the benchmark published when this table was written; the contract in the checkout is
authoritative and ``Checkout.dataset(id)`` is what a run should read.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["BenchmarkPreset", "PRESETS", "preset", "describe", "open_datasets"]


@dataclass(frozen=True)
class BenchmarkPreset:
    """One FluidsBench dataset as this library addresses it."""

    dataset_id: str
    name: str
    status: str                       # "open" (submissions accepted) or "announced"
    domain: str
    splits: tuple[str, ...]
    outputs: tuple[str, ...]
    metric_note: str
    data_note: str = ""
    extra: Mapping[str, Any] = field(default_factory=dict)

    @property
    def is_open(self) -> bool:
        return self.status == "open"


#: The benchmark's datasets, as published on fluidsbench.org/datasets. ``splits`` is what the contract of each dataset
#: publishes for scoring; the exact case sets come from the checkout at run time, never from this table.
PRESETS: dict[str, BenchmarkPreset] = {
    "airfrans": BenchmarkPreset(
        dataset_id="airfrans", name="AirfRANS", status="open", domain="2-D airfoil aerodynamics",
        splits=("full", "scarce", "reynolds_extrapolation", "aoa_extrapolation"),
        outputs=("velocity", "pressure", "wall_shear_stress"),
        metric_note="domain velocity, wall pressure, wall shear (re-integrated, not read) and the force coefficients "
                    "recomputed from the submitted surface pressure; the composite caps the wall-derived terms",
        data_note="the public AirfRANS release (1.000 cases, 2-6 million Reynolds); this repository already reads it "
                  "in pinneapple_simulation.pipelines.airfrans_benchmark",
        extra={"cases": 1000, "splits_sizes": {"full": "800/200", "scarce": "47/200"}}),
    "ahmedml": BenchmarkPreset(
        dataset_id="ahmedml", name="AhmedML", status="open", domain="automotive external aerodynamics",
        splits=("full", "medium", "scarce", "super_scarce", "geometry", "high_drag", "low_drag", "image_wake"),
        outputs=("pressure", "wall_shear_stress", "velocity"),
        metric_note="complete native surface pMean/wall shear and volume pMean/UMean; surface area weighted and volume equal-cell primary; reconstructed forces and seven evaluator-owned profiles",
        data_note="500 Ahmed bodies, source CC BY-SA 4.0, 3.08 TB repository; approximately 83 MB boundary and 5.6 GB volume per case. Use pinned official support preflight before fetching.",
        extra={"cases": 500, "source_revision": "02688c727cdb8dc8678e28abc6bbbb7e93c5fa15", "official_contract_revision": "f82962a3f9c8bd6c48256c23442dbcd1bfc864dc"}),
    "drivaerml": BenchmarkPreset(
        dataset_id="drivaerml", name="DrivAerML", status="open", domain="automotive external aerodynamics",
        splits=("full", "scarce", "geometry", "rear_separation", "high_drag", "medium"),
        outputs=("pressure", "wall_shear_stress", "velocity"),
        metric_note="surface and volume fields; regional diagnostics available but they do not enter the score",
        data_note="484 complete cases of a 500-case designed set", extra={"cases": 484}),
    "drivaernetplusplus": BenchmarkPreset(
        dataset_id="drivaernetplusplus", name="DrivAerNet++", status="open", domain="automotive external aerodynamics",
        splits=("default", "official_test"), outputs=("surface_pressure",),
        metric_note="official external pressure-only task, all 1,154 test designs; area-weighted relative L2 primary, equal-point secondary",
        data_note="Public pressure data CC BY-NC 4.0. No verified commercial licence for this catalog; no native retrieval, training or scoring. External benchmark open does not mean commercial data use is authorized.",
        extra={"official_split": "official_test", "case_count": 1154, "data_licence": "CC BY-NC 4.0",
               "source_doi": "10.7910/DVN/K7PWNJ", "source_version": "1.0",
               "execution_status": "blocked_commercial_data_licence_unverified"}),
    "windsorml": BenchmarkPreset(
        dataset_id="windsorml", name="WindsorML", status="open", domain="automotive external aerodynamics",
        splits=("default",), outputs=("pressure", "wall_shear_stress", "velocity"),
        metric_note="wall-modelled LES, ~300 million cells per simulation; the support is materialised, so predictions "
                    "join onto it by entity",
        data_note="355 designed Windsor bodies", extra={"cells_per_simulation": 3e8}),
    "hiliftaeroml": BenchmarkPreset(
        dataset_id="hiliftaeroml", name="HiLiftAeroML", status="announced", domain="high-lift aircraft aerodynamics",
        splits=("full", "scarce", "geometry", "geometry_scarce", "geometry_super_scarce", "aoa_4", "aoa_12", "aoa_22",
                "aoa_extrapolation", "stall", "deflection"),
        outputs=("pressure", "wall_shear_stress", "velocity"),
        metric_note="the only dataset whose leaderboard carried a submitter's own numbers (GeoTransolver above "
                    "Transolver on this dataset's splits) before the site was rebuilt as a fixture",
        data_note="1.800 cases from 180 NASA CRM-HL geometries", extra={"cases": 1800}),
    "blendednet": BenchmarkPreset(
        dataset_id="blendednet", name="BlendedNet", status="announced", domain="blended-wing-body aerodynamics",
        splits=("geometry_holdout",), outputs=("surface_pressure",),
        metric_note="surface aerodynamics on 999 unique blended-wing bodies", data_note="8.830 converged RANS cases"),
    "vki-ls59": BenchmarkPreset(
        dataset_id="vki-ls59", name="VKI-LS59", status="announced", domain="turbine-cascade aerodynamics",
        splits=("train", "train_8", "train_16", "train_32", "train_64", "train_125", "train_250", "train_500"),
        outputs=("pressure", "velocity", "mach", "temperature"),
        metric_note="PLAID-formatted 2-D compressible RANS; the data-efficiency splits are the interesting ones",
        data_note="839 simulations of the LS59 cascade, spanning incidence and outlet Mach — the closest public "
                  "analogue of a 2-D turbomachinery study", extra={"cases": 839}),
    "rotor37": BenchmarkPreset(
        dataset_id="rotor37", name="Rotor37", status="announced", domain="compressor aerodynamics",
        splits=("train", "train_8", "train_16", "train_32", "train_64", "train_125", "train_250", "train_500",
                "train_1000"),
        outputs=("pressure", "temperature", "velocity"),
        metric_note="3-D RANS of the NASA Rotor 37 blade, geometry and operating condition in, distributed and "
                    "integrated compressor outputs out",
        data_note="1.200 simulations", extra={"cases": 1200}),
    "ground-wing": BenchmarkPreset(
        dataset_id="ground-wing", name="Ground-Wing", status="announced", domain="ground-effect aerodynamics",
        splits=("default",), outputs=("surface_pressure", "velocity"),
        metric_note="770 steady RANS cases: 194 wing variants at four ride heights", data_note="STL geometry per case"),
}


def preset(dataset_id: str) -> BenchmarkPreset:
    """One preset by id, with the ids the contract uses (``vki-ls59``, ``drivaernetplusplus``…)."""
    key = str(dataset_id).strip().lower().replace("+", "plus").replace("_", "-")
    aliases = {"drivaernetpp": "drivaernetplusplus", "windsor": "windsorml", "ahmed": "ahmedml",
               "ls59": "vki-ls59", "rotor-37": "rotor37", "airfrans-1": "airfrans"}
    key = aliases.get(key, key)
    if key not in PRESETS:
        raise KeyError(f"unknown FluidsBench dataset {dataset_id!r}; known: {', '.join(sorted(PRESETS))}")
    return PRESETS[key]


def open_datasets() -> list[BenchmarkPreset]:
    """The datasets the benchmark accepts submissions for, as published."""
    return [p for p in PRESETS.values() if p.is_open]


def describe(*, only_open: bool = False) -> str:
    """The preset table as text, for the command line and the start of a report."""
    rows = open_datasets() if only_open else list(PRESETS.values())
    width = max(len(p.dataset_id) for p in rows)
    lines = [f"{'dataset'.ljust(width)}  {'status':<10} {'splits':<6} domain"]
    for p in rows:
        lines.append(f"{p.dataset_id.ljust(width)}  {p.status:<10} {len(p.splits):<6} {p.domain}")
        lines.append(f"{'':<{width}}  {p.metric_note}")
    return "\n".join(lines)


def score_predictions(release: Any, predictions: Mapping[str, tuple[Sequence[str], Sequence[float]]], *,
                      case_id: str, support_id: str, method: str = "nearest",
                      points: np.ndarray | None = None) -> dict[str, Any]:
    """Score one case's predictions with the benchmark's own reductions.

    ``release`` is a ``SupportRelease`` from ``load_support_release`` — the file the benchmark publishes, already
    digest-verified. ``predictions`` is either ``{prediction_field: (support_ids, values)}`` (joined by id, the exact
    way) or, with ``points``, an array per ``prediction_field`` that has to be transferred onto the support by
    ``method``. Nothing is interpolated on the benchmark's side: the support is always the reference.

    Returns ``{"case_id", "support_id", "metric_values", "coverage"}`` — the values are the published metrics in the
    units the bindings declare (percent where the metric is a percentage). This is the number the benchmark's own
    evaluator would produce for this case, not the official score: the official one is written by their evaluator over
    the whole case set."""
    from pinneapple_arena.fluidsbench import map_to_support, score_support

    case = release.support(case_id, support_id)
    if points is not None:
        mapped = map_to_support(case, points=points, fields={k: v for k, v in predictions.items()}, method=method)
    else:
        joined = {name: values for name, (_ids, values) in predictions.items()}
        first_ids = next(iter(predictions.values()))[0]
        if any(list(ids) != list(first_ids) for ids, _ in predictions.values()):
            raise ValueError("every prediction field must carry the same support ids, in the same order")
        mapped = map_to_support(case, fields=joined, method="by_id", support_ids=list(first_ids))
    score = score_support(case, mapped.values, coverage=mapped.coverage.as_dict())
    return {"case_id": case_id, "support_id": support_id, "metric_values": dict(score.metric_values),
            "coverage": mapped.coverage.as_dict()}

