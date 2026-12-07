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
