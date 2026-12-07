import pytest
from pinneapple_data.versioning import SnapshotStore


def test_snapshot_roundtrip(tmp_path):
    store = SnapshotStore(tmp_path / "store")
    source = tmp_path / "data.csv"
    source.write_bytes(b"x,y\n1,2\n")
    first = store.create({"data.csv": source}, metadata={"parser": "1"})
    source.write_bytes(b"x,y\n2,3\n")
    second = store.create({"data.csv": source}, metadata={"parser": "2"}, parent=first)
    assert store.diff(first, second)["changed"] == ["data.csv"]
    assert store.diff(first, second)["metadata_changed"]
    store.set_ref("main", second)
    assert store.rollback("main") == first
    assert store.resolve("main") == first
    restored = store.restore(first, tmp_path / "restored")
    assert (restored / "data.csv").read_bytes() == b"x,y\n1,2\n"


def test_corruption(tmp_path):
    store = SnapshotStore(tmp_path / "store")
    source = tmp_path / "data"
    source.write_bytes(b"original")
    key = store.create({"data": source}, metadata={})
    digest = store.read(key)["files"]["data"]
    (store.root / "blobs" / digest).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="integrity"):
        store.restore(key, tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_traversal(tmp_path):
    store = SnapshotStore(tmp_path / "store")
    with pytest.raises(ValueError):
        store.create({"../escape": tmp_path / "data"}, metadata={})


def test_recipe_replay(tmp_path):
    from pinneapple_data.versioning import (PipelineStep, ReproductionRecipe,
                                           capture_recipe, reproduce)
    store = SnapshotStore(tmp_path / "store")
    source = tmp_path / "data"
    source.write_text("2")
    recipe = ReproductionRecipe(code_commit="abc", library_version="1", seed=42,
        steps=[PipelineStep(operation="read", version="1")], expected_metrics={"value": 2.0})
    key = capture_recipe(store, {"data": source}, recipe)
    def read(workspace, *, seed):
        assert seed == 42
        return {"value": float((workspace / "data").read_text())}
    result = reproduce(store, key, tmp_path / "replay", operations={("read", "1"): read},
                       code_commit="abc", library_version="1")
    assert result["comparison"]["passed"]
    with pytest.raises(ValueError, match="version"):
        reproduce(store, key, tmp_path / "wrong", operations={}, code_commit="def", library_version="1")


def test_metric_comparison():
    from pinneapple_data.versioning import compare_metrics
    assert compare_metrics({"loss": 1.0}, {"loss": 1.001}, atol=.002)["passed"]
    assert not compare_metrics({"loss": 1.0}, {})["passed"]
    assert not compare_metrics({"loss": 1.0}, {"loss": float("nan")})["passed"]
    assert not compare_metrics({}, {})["passed"]
