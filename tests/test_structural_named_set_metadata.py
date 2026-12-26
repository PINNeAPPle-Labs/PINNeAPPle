"""Named-set storage metadata; opaque labels only, no geometry operations."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from pinneapple_data.cae.model import CellBlock, Mesh
from pinneapple_data.cae.structural import StructuralRun


class MemoryGroup(dict):
    def __init__(self):
        super().__init__()
        self.attrs = {}

    def __getitem__(self, key):
        if "/" in key:
            first, rest = key.split("/", 1)
            return super().__getitem__(first)[rest]
        return super().__getitem__(key)

    def require_group(self, name):
        return self.setdefault(name, MemoryGroup())

    def array_keys(self):
        return [key for key, value in self.items() if isinstance(value, np.ndarray)]


def opaque_run():
    frames = [
        Mesh(
            points=np.zeros((4, 3)),
            blocks=[
                CellBlock("opaque", np.array([[0], [1]])),
                CellBlock("opaque", np.array([[2]])),
            ],
            node_sets={"shared": np.array([3, 0]), "empty": np.array([], dtype=np.int64)},
            cell_sets={"shared": np.array([2, 0]), "empty": np.array([], dtype=np.int64)},
        )
        for _ in range(2)
    ]
    return StructuralRun(frames=frames, times=np.array([0.0, 1.0]))


@pytest.fixture
def memory_store(monkeypatch, tmp_path):
    group = MemoryGroup()
    monkeypatch.setitem(sys.modules, "zarr", SimpleNamespace(open_group=lambda *a, **kw: group))

    def write_array(group, name, data):
        group[name] = data.copy()

    monkeypatch.setitem(
        sys.modules, "pinneapple_data.zarr_store", SimpleNamespace(_create_array=write_array)
    )
    path = tmp_path / "opaque.zarr"
    opaque_run().to_zarr(path)
    return group, path


def assert_sets(run):
    for frame in run.frames:
        assert set(frame.node_sets) == {"shared", "empty"}
        assert set(frame.cell_sets) == {"shared", "empty"}
        np.testing.assert_array_equal(frame.node_sets["shared"], [3, 0])
        np.testing.assert_array_equal(frame.cell_sets["shared"], [2, 0])
        assert frame.node_sets["empty"].dtype == np.int64
        assert frame.cell_sets["empty"].dtype == np.int64
        assert not frame.node_sets["empty"].size
        assert not frame.cell_sets["empty"].size
    assert not np.shares_memory(
        run.frames[0].node_sets["shared"], run.frames[1].node_sets["shared"]
    )
    assert not np.shares_memory(
        run.frames[0].cell_sets["shared"], run.frames[1].cell_sets["shared"]
    )


def test_serialized_sets_keep_identity_order_and_frame_ownership(memory_store):
    group, path = memory_store
    meta = json.loads(group.attrs["meta"])
    assert meta["node_sets"]["shared"] == [3, 0]
    assert meta["cell_sets"]["shared"] == [2, 0]
    assert_sets(StructuralRun.from_zarr(path))


@pytest.mark.parametrize("missing", ["node_sets", "cell_sets"])
def test_legacy_store_may_omit_either_key(memory_store, missing):
    group, path = memory_store
    meta = json.loads(group.attrs["meta"])
    del meta[missing]
    group.attrs["meta"] = json.dumps(meta)
    other = "cell_sets" if missing == "node_sets" else "node_sets"
    for frame in StructuralRun.from_zarr(path).frames:
        assert getattr(frame, missing) == {}
        assert set(getattr(frame, other)) == {"shared", "empty"}


@pytest.mark.parametrize("kind,limit", [("node_sets", 4), ("cell_sets", 3)])
@pytest.mark.parametrize("bad", [None, -1, True, 0.5, "0", [0], "limit"])
def test_invalid_serialized_positional_indices_are_refused(memory_store, kind, limit, bad):
    group, path = memory_store
    meta = json.loads(group.attrs["meta"])
    meta[kind]["shared"] = [limit if bad == "limit" else bad]
    group.attrs["meta"] = json.dumps(meta)
    with pytest.raises(ValueError, match=kind):
        StructuralRun.from_zarr(path)


def test_real_optional_zarr_roundtrip(tmp_path):
    pytest.importorskip("zarr")
    path = tmp_path / "real.zarr"
    opaque_run().to_zarr(path)
    assert_sets(StructuralRun.from_zarr(path))
