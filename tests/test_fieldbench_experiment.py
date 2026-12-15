"""The architecture library, the the reference operator framework bridge, and the experiment runner that files a result."""
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pinneapple_arena.fieldbench import (  # noqa: E402
    ExperimentSettings,
    OpenDatasetSpec,
    aggregate,
    catalog_architectures,
    resolve_architectures,
    run_experiment,
)
from pinneapple_arena.fieldbench.external import (  # noqa: E402
    PhysicsNeMoUnavailable,
    availability,
    build_external_specs,
)


def _dataset(tmp_path: Path, cases: int = 6, geometries: int = 3, points: int = 24) -> OpenDatasetSpec:
    (tmp_path / "cases").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    entries = []
    for i in range(cases):
        xy = rng.uniform(0, 1, (points, 2))
        q = 0.005 + 0.004 * (i % 3)
        rpm = 1450.0 + 800 * (i // 3)
        np.savez(tmp_path / "cases" / f"c{i}.npz", xy=xy,
                 p=(q * 1e4) * np.exp(-((xy[:, 0] - 0.5) ** 2 + (xy[:, 1] - 0.5) ** 2)) + rpm / 100.0,
                 u=np.sin(xy[:, 0]) * q, v=np.cos(xy[:, 1]) * q)
        entries.append({"id": f"c{i}", "geometry_id": f"g{i % geometries}", "path": f"cases/c{i}.npz",
                        "design": {"flow_rate_m3s": q, "rpm": rpm}})
    doc = {"schema": "pinneapple-open-dataset-v1", "name": "pump-toy", "format": "npz", "coordinates": "xy",
           "fields": {"pressure": "p", "velocity_x": "u", "velocity_y": "v"},
           "design": ["flow_rate_m3s", "rpm"],
           "units": {"coordinates": "m", "pressure": "Pa", "velocity_x": "m/s", "velocity_y": "m/s"},
           "cases": entries, "splits": {"fractions": [0.34, 0.33, 0.33], "by": "geometry", "seed": 0}}
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return OpenDatasetSpec.load(path)


# -- the library -----------------------------------------------------------------------------------------------


def test_the_catalog_reports_the_source_of_every_row():
    rows = {row["name"]: row for row in catalog_architectures()}
    assert rows["transolver"]["source"] == "pinneapple"
    assert rows["geotransolver"]["source"] == "physicsnemo"
    assert rows["geotransolver"]["best_for"] or rows["geotransolver"]["notes"]
    assert all("available" in row for row in rows.values())


def test_resolving_an_unknown_architecture_names_the_ones_that_exist():
    with pytest.raises(KeyError, match="Available"):
        resolve_architectures(["transolvr"])


def test_resolve_keeps_the_order_the_caller_asked_for():
    specs = resolve_architectures(["pointnet", "transolver"], out_dim=2, extra_dim=1)
    assert [s["name"] for s in specs] == ["pointnet", "transolver"]
    assert all(s["source"] == "pinneapple" for s in specs)


def test_a_native_row_and_a_bridged_row_both_build():
    specs = {s["name"]: s for s in resolve_architectures(["transolver", "geotransolver"], out_dim=2, extra_dim=2)}
    for name, spec in specs.items():
        if name == "geotransolver" and availability()["geotransolver"]:
            continue
        model = spec["build"]()
        x = torch.randn(2, 16, 3)
        extra = torch.randn(2, 16, 2)
        out = model(x=x, extra=extra, thickness=torch.ones(2, 16))
        assert out.shape == (2, 16, 2)


# -- the the reference operator framework bridge ------------------------------------------------------------------------------------


@pytest.mark.skipif(availability().get("geotransolver") == "", reason="physicsnemo is installed")
def test_without_physicsnemo_the_bridge_says_so_instead_of_inventing_a_model():
    spec = build_external_specs(out_dim=1)[0]
    with pytest.raises(PhysicsNeMoUnavailable):
        spec["build"]()


@pytest.mark.skipif(not all(v == "" for v in availability().values()), reason="physicsnemo not installed")
def test_the_bridged_rows_are_the_library_models_with_the_benchmark_interface():
    x = torch.randn(2, 12, 3)
    extra = torch.randn(2, 12, 2)
    for spec in build_external_specs(out_dim=2, extra_dim=2):
        steady = spec["build"]()(x=x, extra=extra, thickness=torch.ones(2, 12))
        assert steady.shape == (2, 12, 2)
    for spec in build_external_specs(out_dim=2, extra_dim=2, transient=True):
        transient = spec["build"]()(x=x, extra=extra, thickness=torch.ones(2, 12),
                                    time=torch.linspace(0, 1, 3).repeat(2, 1))
        assert transient.shape == (2, 3, 12, 2)


# -- the experiment --------------------------------------------------------------------------------------------


@pytest.mark.skipif(not all(v == "" for v in availability().values()), reason="physicsnemo not installed")
def test_an_experiment_files_the_run_of_every_architecture(tmp_path):
    spec = _dataset(tmp_path / "data")
    settings = ExperimentSettings(epochs=1, seeds=(0,), n_boot=20, patience=5)
    result = run_experiment(spec, architectures=["transolver", "geotransolver"], settings=settings,
                            out_dir=tmp_path / "run")
    names = [row["architecture"] for row in result["rows"]]
    assert set(names) == {"transolver", "geotransolver"}
    assert all(row["seeds_completed"] == 1 for row in result["rows"])
    sources = {row["architecture"]: row["source"] for row in result["rows"]}
    assert sources["geotransolver"] == "physicsnemo"
    for key in ("config", "metrics", "leaderboard", "report"):
        assert Path(result["paths"][key]).is_file()
    config = json.loads(Path(result["paths"]["config"]).read_text())
    assert config["dataset"]["name"] == "pump-toy"
    assert config["settings"]["seeds"] == [0]
    report = Path(result["paths"]["report"]).read_text()
    assert "One seed only" in report                    # a single seed is called a number, not a ranking
    assert "units" in report


def test_an_architecture_that_cannot_run_does_not_take_the_table_down(tmp_path, monkeypatch):
    spec = _dataset(tmp_path / "data")
    broken = {"name": "broken", "family": "operator", "source": "custom",
              "build": lambda: (_ for _ in ()).throw(RuntimeError("boom")), "uses_parts": False, "uses_extra": True}
    good = resolve_architectures(["pointnet"], out_dim=3, extra_dim=2)[0]
    monkeypatch.setattr("pinneapple_arena.fieldbench.library.resolve", lambda *a, **k: [broken, good])
    result = run_experiment(spec, architectures=["broken", "pointnet"], settings=ExperimentSettings(
        epochs=1, seeds=(0,), n_boot=10))
    rows = {row["architecture"]: row for row in result["rows"]}
    assert rows["broken"]["rel_l2_mean"] is None
    assert rows["broken"]["failed"] == 1
    assert rows["pointnet"]["rel_l2_mean"] is not None


def test_the_table_ranks_a_row_with_a_failed_seed_after_the_complete_ones():
    rows = aggregate([
        {"architecture": "a", "status": "ok", "rel_l2": 0.3, "r2": 0.8, "source": "pinneapple", "family": "point"},
        {"architecture": "b", "status": "ok", "rel_l2": 0.1, "r2": 0.9, "source": "pinneapple", "family": "operator"},
        {"architecture": "b", "status": "failed", "error": "boom"},
        {"architecture": "c", "status": "ok", "rel_l2": 0.2, "r2": 0.85, "source": "pinneapple", "family": "operator"},
    ])
    assert [r["architecture"] for r in rows] == ["c", "a", "b"]
    assert rows[-1]["failed"] == 1


def test_the_settings_are_validated_before_anything_trains():
    with pytest.raises(ValueError, match="seeds"):
        ExperimentSettings(seeds=(0, 0)).validate()
    with pytest.raises(ValueError, match="budget_seconds"):
        ExperimentSettings(budget_seconds=0.0).validate()
    with pytest.raises(ValueError, match="scale"):
        ExperimentSettings(scale="enormous").validate()


def test_a_wall_clock_budget_stops_training_early(tmp_path):
    from pinneapple_arena.fieldbench import FieldDataset, FieldSample, train_field_model

    rng = np.random.default_rng(0)
    samples = [FieldSample(id=f"s{i}", points=rng.normal(size=(64, 3)).astype("float32"),
                           values=rng.normal(size=(64, 1)).astype("float32")) for i in range(4)]
    dataset = FieldDataset(name="tiny", samples=samples,
                           splits={"train": ["s0", "s1"], "val": ["s2"], "test": ["s3"]})
    spec = resolve_architectures(["transolver_lite"], out_dim=1)[0]
    model = spec["build"]()
    hist = train_field_model(model, dataset, train_ids=["s0", "s1"], val_ids=["s2"], epochs=500,
                             batch_size=1, budget_seconds=1e-6)
    assert hist["budget_hit"] is True
    assert hist["epochs_run"] == 1


# -- a prediction that is the mean --------------------------------------------------------------------------------


def test_the_spread_of_a_prediction_separates_a_field_from_a_mean():
    import math

    from pinneapple_arena.fieldbench.experiment import STALL_SPREAD, _prediction_spread

    rng = np.random.default_rng(0)
    truth = [rng.normal(size=(50, 2)) for _ in range(3)]
    follows = [t * 0.9 + 0.1 for t in truth]                 # the same shape, 10 % smaller: still a field
    flat = [np.full_like(t, t.mean(axis=0)) for t in truth]  # the mean of each case, node by node
    assert _prediction_spread(follows, truth) == pytest.approx(0.9, abs=1e-9)
    assert _prediction_spread(flat, truth) < STALL_SPREAD
    # a channel the reference does not move carries no information: it is left out, and with no channel left the
    # answer is "not measured" rather than a confident zero
    still = [np.full((20, 2), 3.0)]
    assert math.isnan(_prediction_spread(still, still))
    # two different point sets are not compared at all
    assert math.isnan(_prediction_spread([np.zeros((10, 2))], [np.zeros((11, 2))]))


def test_a_run_that_stalls_on_the_mean_says_so_instead_of_reporting_the_number(tmp_path, monkeypatch):
    """A row that can only output the mean reports a relative L2 that describes the data, not the model. The run has to
    say which of the two the number is — so the model here is, on purpose, one that can only output a constant."""
    import torch

    spec = _dataset(tmp_path / "data")

    class _MeanOnly(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.level = torch.nn.Parameter(torch.zeros(1, 1, 3))

        def forward(self, x=None, **_):                      # noqa: ANN001 -- the trainer's keyword batch
            return self.level.expand(x.shape[0], x.shape[1], self.level.shape[-1])

    only = {"name": "mean-only", "family": "operator", "source": "custom", "build": _MeanOnly,
            "uses_parts": False, "uses_extra": False}
    monkeypatch.setattr("pinneapple_arena.fieldbench.library.resolve", lambda *a, **k: [only])
    result = run_experiment(spec, architectures=["mean-only"],
                            settings=ExperimentSettings(epochs=20, seeds=(0,), n_boot=10, patience=20),
                            out_dir=tmp_path / "run")
    row = result["rows"][0]
    assert row["stalled"] is True and row["pred_spread"] < 0.05
    assert "⚠" in result["table"] and "predicting a constant" in result["table"]
    report = Path(result["paths"]["report"]).read_text()
    assert "## Warnings" in report and "reproducing the mean" in report
    metrics = json.loads(Path(result["paths"]["metrics"]).read_text())
    assert metrics["trials"][0]["stalled"] is True and metrics["trials"][0]["pred_spread"] < 0.05
