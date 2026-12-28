"""Memory beside accuracy on the leaderboard, measured rather than inferred from the parameter count."""
from __future__ import annotations

import ctypes
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pinneapple_arena.fieldbench import memory
from pinneapple_arena.fieldbench.experiment import _mean, _table, aggregate, run_experiment
from pinneapple_arena.fieldbench.memory import (
    BYTES,
    TRAINING_COPIES,
    Trial,
    footprint,
    peak_rss_bytes,
    rss_bytes,
)


# -- the measurement ---------------------------------------------------------
def test_the_resident_set_is_readable_and_not_zero():
    assert rss_bytes() > 0


def test_the_module_imports_where_there_is_no_resource_module(monkeypatch):
    """Windows has none, and the import took the whole ``fieldbench`` package down with it."""
    monkeypatch.setitem(sys.modules, "resource", None)                  # makes ``import resource`` raise ImportError
    spec = importlib.util.spec_from_file_location("memory_without_resource", memory.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.resource is None


def test_a_failed_windows_call_is_not_reported_as_a_measurement(monkeypatch):
    """The API returns 0 on failure. Subtracting two failed readings gave a delta of 0 bytes, which looks measured."""
    kernel32 = SimpleNamespace(GetCurrentProcess=lambda: -1, K32GetProcessMemoryInfo=lambda *args: 0)
    monkeypatch.setattr(ctypes, "WinDLL", lambda *args, **kwargs: kernel32, raising=False)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "psutil", None)                    # it would answer before the Windows call

    assert memory._windows_working_set() is None
    assert rss_bytes() == 0 and peak_rss_bytes() == 0                   # 0 is documented as "could not be read"
    with Trial() as trial:
        pass
    assert trial.delta is None


def test_a_delta_needs_both_readings(monkeypatch):
    monkeypatch.setattr(memory, "rss_bytes", lambda: 500)
    assert memory.rss_delta_bytes(300) == 200
    assert memory.rss_delta_bytes(0) is None
    monkeypatch.setattr(memory, "rss_bytes", lambda: 0)
    assert memory.rss_delta_bytes(300) is None


def test_the_peak_is_reported_in_bytes_on_this_platform():
    # ru_maxrss is bytes on macOS and kilobytes on Linux; a process is at least a megabyte either way
    assert peak_rss_bytes() > 1_000_000


def test_the_footprint_follows_from_the_parameter_count():
    report = footprint(torch.nn.Linear(10, 10))
    assert report["bytes_parameters"] == 110 * BYTES
    assert report["bytes_training"] == 110 * BYTES * TRAINING_COPIES


def test_the_training_footprint_is_the_four_copies_a_step_holds():
    assert TRAINING_COPIES == 4, "weights, gradients and two Adam moments"
    assert BYTES == 4


def test_an_uninitialised_parameter_is_skipped_rather_than_raising():
    lazy = torch.nn.LazyLinear(10)
    assert footprint(lazy)["bytes_parameters"] == 0
    lazy(torch.zeros(1, 10))
    assert footprint(lazy)["bytes_parameters"] > 0


def test_the_trial_context_manager_reports_a_delta():
    with Trial() as trial:
        block = torch.zeros(1_000_000)
    assert trial.delta >= 0
    assert block.numel() == 1_000_000


# -- the aggregate and the table --------------------------------------------
def _trial(name="m", seed=0, **extra):
    base = {"architecture": name, "seed": seed, "status": "ok", "rel_l2": 0.3, "r2": 0.8,
            "pred_spread": 0.2, "params_m": 0.5, "train_seconds": 1.0}
    base.update(extra)
    return base


def test_the_mean_of_a_field_that_no_trial_recorded_is_none():
    assert _mean([_trial()], "bytes_training") is None


def test_the_mean_ignores_the_trials_that_did_not_record_it():
    rows = [_trial(bytes_training=100.0), _trial(seed=1, bytes_training=300.0), _trial(seed=2)]
    assert _mean(rows, "bytes_training") == pytest.approx(200.0)


def test_the_aggregate_carries_the_cost_columns():
    rows = aggregate([
        _trial(bytes_parameters=1000.0, bytes_training=4000.0, rss_delta_bytes=8000.0, latency_ms=2.0),
        _trial(seed=1, bytes_parameters=1000.0, bytes_training=4000.0, rss_delta_bytes=12000.0, latency_ms=4.0),
    ])
    assert len(rows) == 1
    row = rows[0]
    assert row["bytes_parameters"] == pytest.approx(1000.0)
    assert row["bytes_training"] == pytest.approx(4000.0)
    assert row["rss_delta_bytes"] == pytest.approx(10000.0)
    assert row["latency_ms"] == pytest.approx(3.0)


def test_the_table_prints_the_latency_and_the_memory_beside_the_accuracy():
    rows = aggregate([_trial(bytes_training=4_000_000.0, latency_ms=2.5)])
    table = _table(rows)
    header = table.splitlines()[0]
    assert "latency (ms)" in header
    assert "memory (MB)" in header
    assert "Rel L2" in header
    body = table.splitlines()[2]
    assert "2.5" in body
    assert "4" in body, "4 MB of training memory"


def test_a_row_without_a_memory_figure_prints_a_dash_rather_than_a_zero():
    table = _table(aggregate([_trial()]))
    assert "—" in table.splitlines()[2]


# -- end to end --------------------------------------------------------------
def _dataset(root: Path) -> Path:
    (root / "cases").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    entries = []
    for i in range(6):
        xy = rng.uniform(0, 1, (24, 2))
        q = 0.005 + 0.004 * (i % 3)
        rpm = 1450.0 + 800 * (i // 3)   # a constant design channel is refused, and rightly
        np.savez(root / "cases" / f"c{i}.npz", xy=xy,
                 p=(q * 1e4) * np.exp(-((xy[:, 0] - 0.5) ** 2 + (xy[:, 1] - 0.5) ** 2)) + rpm / 100.0,
                 u=np.sin(xy[:, 0]) * q, v=np.cos(xy[:, 1]) * q)
        entries.append({"id": f"c{i}", "geometry_id": f"g{i % 3}", "path": f"cases/c{i}.npz",
                        "design": {"flow_rate_m3s": q, "rpm": rpm}})
    doc = {"schema": "pinneapple-open-dataset-v1", "name": "pump-toy", "format": "npz", "coordinates": "xy",
           "fields": {"pressure": "p", "velocity_x": "u", "velocity_y": "v"},
           "design": ["flow_rate_m3s", "rpm"],
           "units": {"coordinates": "m", "pressure": "Pa", "velocity_x": "m/s", "velocity_y": "m/s"},
           "cases": entries, "splits": {"fractions": [0.34, 0.33, 0.33], "by": "geometry", "seed": 0}}
    path = root / "dataset.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_an_experiment_records_the_cost_of_every_trial(tmp_path):
    from pinneapple_arena.fieldbench import ExperimentSettings, OpenDatasetSpec

    spec = OpenDatasetSpec.load(_dataset(tmp_path / "data"))
    settings = ExperimentSettings(epochs=1, seeds=(0, 1), n_boot=20, patience=5)
    result = run_experiment(spec, architectures=["transolver_lite"], settings=settings,
                            out_dir=tmp_path / "run")

    assert len(result["trials"]) == 2, "two seeds"
    for trial in result["trials"]:
        assert trial["status"] == "ok"
        assert trial["bytes_parameters"] > 0
        assert trial["bytes_training"] == trial["bytes_parameters"] * TRAINING_COPIES
        assert trial["latency_ms"] is not None
        assert trial["rss_delta_bytes"] is not None

    row = result["rows"][0]
    assert row["seeds_completed"] == 2
    assert row["bytes_training"] > 0
    assert "memory (MB)" in result["table"]

    metrics = json.loads(Path(result["paths"]["metrics"]).read_text())
    assert all("bytes_training" in trial for trial in metrics["trials"])
