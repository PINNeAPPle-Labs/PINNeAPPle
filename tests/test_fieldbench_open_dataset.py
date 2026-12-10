"""The open dataset contract: a folder and a dataset.json, read into the benchmark's samples."""
import json
from pathlib import Path

import numpy as np
import pytest

from pinneapple_arena.fieldbench import OpenDatasetError, OpenDatasetSpec


def _write_npz_dataset(root: Path, *, cases: int = 6, geometries: int = 3, points: int = 40,
                       splits: dict | None = None, units: dict | None = None,
                       design: list | None = None, schema: str = "pinneapple-open-dataset-v1") -> Path:
    (root / "cases").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    entries = []
    for i in range(cases):
        n = points + i
        xy = rng.uniform(0, 1, (n, 2))
        q = 0.005 + 0.004 * (i % 3)
        rpm = 1450.0 + 800 * (i // 3)
        np.savez(root / "cases" / f"c{i}.npz", xy=xy,
                 p=(q * 1e4) * np.exp(-((xy[:, 0] - 0.5) ** 2 + (xy[:, 1] - 0.5) ** 2)) + rpm / 100.0,
                 u=np.sin(xy[:, 0]) * q, v=np.cos(xy[:, 1]) * q)
        entries.append({"id": f"c{i}", "geometry_id": f"g{i % geometries}", "path": f"cases/c{i}.npz",
                        "design": {"flow_rate_m3s": q, "rpm": rpm}})
    doc = {
        "schema": schema,
        "name": "pump-toy",
        "description": "two speeds, three volutes",
        "format": "npz",
        "coordinates": "xy",
        "fields": {"pressure": "p", "velocity_x": "u", "velocity_y": "v"},
        "design": ["flow_rate_m3s", "rpm"],
        "units": units if units is not None else {"coordinates": "m", "pressure": "Pa",
                                                  "velocity_x": "m/s", "velocity_y": "m/s"},
        "cases": entries,
        "splits": splits if splits is not None else {"fractions": [0.68, 0.16, 0.16], "by": "geometry", "seed": 0},
    }
    if design is not None:
        doc["design"] = design
    path = root / "dataset.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_a_folder_and_a_file_become_samples(tmp_path):
    spec = OpenDatasetSpec.load(_write_npz_dataset(tmp_path))
    dataset = spec.build()
    assert len(dataset) == 6
    assert set(dataset.splits) == {"train", "val", "test"}
    assert sum(len(v) for v in dataset.splits.values()) == 6
    sample = dataset[dataset.splits["train"][0]]
    assert sample.points.shape[1] == 3                     # 2-D input is lifted to the benchmark's 3-D contract
    assert np.allclose(sample.points[:, 2], 0.0)
    assert sample.values.shape[1] == 3
    assert sample.extra.shape == (sample.n_points, 2)      # the design vector, on every node
    assert sample.meta["design"]["rpm"] in (1450.0, 2250.0)


def test_the_split_keeps_a_geometry_on_one_side(tmp_path):
    spec = OpenDatasetSpec.load(_write_npz_dataset(tmp_path, cases=9, geometries=3))
    partition = {}
    for name, ids in spec.resolve_splits().items():
        for case_id in ids:
            case = next(c for c in spec.cases if c["id"] == case_id)
            partition.setdefault(case["geometry_id"], set()).add(name)
    assert all(len(where) == 1 for where in partition.values())
    assert len(partition) == 3


def test_the_unit_block_is_required_and_can_decline_to_answer(tmp_path):
    bad = _write_npz_dataset(tmp_path / "a", units={"coordinates": "m"})
    with pytest.raises(OpenDatasetError, match="units"):
        OpenDatasetSpec.load(bad)
    ok = _write_npz_dataset(tmp_path / "b", units={"coordinates": "m", "pressure": "unknown",
                                                   "velocity_x": "m/s", "velocity_y": "m/s"})
    assert OpenDatasetSpec.load(ok).units["pressure"] == "unknown"


def test_a_constant_design_parameter_is_refused(tmp_path):
    path = _write_npz_dataset(tmp_path)
    doc = json.loads(path.read_text())
    for case in doc["cases"]:
        case["design"]["rpm"] = 1450.0
    path.write_text(json.dumps(doc))
    with pytest.raises(OpenDatasetError, match="same value on every case"):
        OpenDatasetSpec.load(path)


def test_leakage_across_explicit_splits_is_refused(tmp_path):
    path = _write_npz_dataset(tmp_path)
    doc = json.loads(path.read_text())
    doc["splits"] = {"train": ["c0", "c1"], "val": ["c1"], "test": ["c2", "c3", "c4", "c5"]}
    path.write_text(json.dumps(doc))
    with pytest.raises(OpenDatasetError, match="more than one partition|leakage"):
        OpenDatasetSpec.load(path)


def test_a_missing_case_file_names_the_case(tmp_path):
    path = _write_npz_dataset(tmp_path)
    (tmp_path / "cases" / "c2.npz").unlink()
    with pytest.raises(OpenDatasetError, match="c2"):
        OpenDatasetSpec.load(path)


def test_the_design_must_be_declared(tmp_path):
    path = _write_npz_dataset(tmp_path, design=[])
    with pytest.raises(OpenDatasetError, match="design must name the parameters"):
        OpenDatasetSpec.load(path)


def test_the_schema_is_pinned(tmp_path):
    path = _write_npz_dataset(tmp_path, schema="something-else-v1")
    with pytest.raises(OpenDatasetError, match="schema"):
        OpenDatasetSpec.load(path)


def test_a_csv_case_is_read_the_same_way(tmp_path):
    (tmp_path / "cases").mkdir()
    rows = ["x,y,p,u"] + [f"{0.01 * i},{0.02 * i},{100 + i},{i}" for i in range(30)]
    (tmp_path / "cases" / "c0.csv").write_text("\n".join(rows) + "\n")
    cases = [{"id": f"c{i}", "geometry_id": f"g{i}", "path": "cases/c0.csv", "design": {"rpm": 1450 + 400 * i}}
             for i in range(4)]
    doc = {"schema": "pinneapple-open-dataset-v1", "name": "csv-toy", "format": "csv",
           "coordinates": ["x", "y"], "fields": {"pressure": "p", "velocity_x": "u"},
           "design": ["rpm"], "units": {"coordinates": "m", "pressure": "Pa", "velocity_x": "m/s"},
           "cases": cases,
           "splits": {"train": ["c0", "c1"], "val": ["c2"], "test": ["c3"]}}
    (tmp_path / "dataset.json").write_text(json.dumps(doc))
    spec = OpenDatasetSpec.load(tmp_path / "dataset.json")
    sample = spec.read_case(spec.cases[0])
    assert sample.n_points == 30
    assert sample.values.shape == (30, 2)
    assert sample.points.shape == (30, 3)


def test_the_fingerprint_follows_the_files(tmp_path):
    path = _write_npz_dataset(tmp_path)
    spec = OpenDatasetSpec.load(path)
    first = spec.fingerprint()
    assert first == OpenDatasetSpec.load(path).fingerprint()
    with np.load(tmp_path / "cases" / "c0.npz") as data:
        arrays = {k: data[k] for k in data.files}
    arrays["p"] = arrays["p"] + 1.0
    np.savez(tmp_path / "cases" / "c0.npz", **arrays)
    assert OpenDatasetSpec.load(path).fingerprint() != first


def test_the_manifest_records_the_contract_without_the_data(tmp_path):
    manifest = OpenDatasetSpec.load(_write_npz_dataset(tmp_path)).manifest()
    assert manifest["n_cases"] == 6
    assert manifest["splits"] == {"train": 2, "val": 2, "test": 2}
    assert manifest["units"]["pressure"] == "Pa"
    assert manifest["design"] == ["flow_rate_m3s", "rpm"]
    assert len(manifest["fingerprint"]) == 64
