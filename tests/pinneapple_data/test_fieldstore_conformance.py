"""The ``FieldStore`` contract: every backend round-trips exactly, refuses by name, and tells the truth about interop.

The three things this file proves, in the order the campaign asks for them:

* **exactness** -- for every mesh kind a store declares, ``read(write(b))`` is the bundle that was written, digest
  verified. Not "it loaded": a tampered container is refused, and that is a separate test.
* **refusal** -- a store asked for a kind it cannot hold raises :class:`StoreLoss` naming store, kind and reason,
  instead of writing something poorer.
* **interoperability** -- what each store says a *third-party* reader can see is checked with that third-party reader
  (``h5py``, ``zarr``, ``meshio``, ``pyarrow``, ``json``), never with this library. A declaration that drifts from the
  file is the failure mode this test exists for.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from pinneapple_data.fieldstore import (
    STORES,
    FieldStore,
    StoreLoss,
    open_store,
    store_for,
)
from pinneapple_data.schema import AxisSpec, Field, PhysicsDataBundle
from pinneapple_data.schema.models import ArrayRef, Mesh


# ── fixtures: one bundle per mesh kind ───────────────────────────────────────────────────────────────────────
def grid_bundle() -> PhysicsDataBundle:
    x, y = np.linspace(0.0, 1.0, 8), np.linspace(0.0, 2.0, 5)
    p = np.add.outer(x, y)
    u = np.stack([p, 2.0 * p], axis=-1)
    return PhysicsDataBundle.from_arrays(
        {"axis:x": x, "axis:y": y, "field:p": p, "field:u": u},
        fields=[Field.from_array("p", p, unit="Pa", axes=("x", "y")),
                Field.from_array("u", u, unit="m/s", axes=("x", "y"), components=("u", "v"))],
        axes=[AxisSpec("x", "m"), AxisSpec("y", "m")], source="grid fixture", license="cc-by-4.0")


def series_bundle() -> PhysicsDataBundle:
    """A grid with a time axis: the temporal requirement, and the case where a field is not node-aligned."""
    t, x = np.linspace(0.0, 1.0, 6), np.linspace(0.0, 1.0, 9)
    u = np.sin(t)[:, None] * np.cos(x)[None, :]
    return PhysicsDataBundle.from_arrays(
        {"axis:t": t, "axis:x": x, "field:u": u},
        fields=[Field.from_array("u", u, unit="K", axes=("t", "x"))],
        axes=[AxisSpec("t", "s"), AxisSpec("x", "m")], source="series fixture", license="cc-by-4.0")


def cloud_bundle() -> PhysicsDataBundle:
    points = np.random.default_rng(3).random((12, 3))
    p = np.arange(12.0)
    return PhysicsDataBundle.from_arrays(
        {"mesh:nodes": points, "field:p": p},
        fields=[Field.from_array("p", p, unit="Pa")],
        mesh=Mesh(kind="point-cloud", dimension=3, nodes=ArrayRef(key="mesh:nodes", shape=(12, 3), dtype="float64")),
        source="cloud fixture", license="cc-by-4.0")


def mesh_bundle() -> PhysicsDataBundle:
    nodes = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    cells = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    p = np.array([0.0, 1.0, 2.0, 3.0])
    return PhysicsDataBundle.from_arrays(
        {"mesh:nodes": nodes, "mesh:cells": cells, "field:p": p},
        fields=[Field.from_array("p", p, unit="Pa")],
        mesh=Mesh(kind="unstructured", dimension=2, nodes=ArrayRef(key="mesh:nodes", shape=(4, 3), dtype="float64"),
                  cells=ArrayRef(key="mesh:cells", shape=(2, 3), dtype="int64"), cell_types=["triangle"]),
        source="mesh fixture", license="cc-by-4.0")


def table_bundle() -> PhysicsDataBundle:
    value = np.arange(10.0)
    return PhysicsDataBundle.from_arrays(
        {"field:value": value}, fields=[Field.from_array("value", value, unit="W")],
        mesh=Mesh(kind="none"), source="table fixture", license="cc-by-4.0")


FIXTURES = {"grid": grid_bundle, "series": series_bundle, "cloud": cloud_bundle,
            "mesh": mesh_bundle, "table": table_bundle}

#: Which fixture uses which mesh kind -- the axis of the refusal matrix.
KIND_OF = {"grid": "grid", "series": "grid", "cloud": "point-cloud", "mesh": "unstructured", "table": "none"}

def _importable(module: str) -> bool:
    if not module:
        return True
    try:
        __import__(module)
        return True
    except ImportError:
        return False


def stores() -> list[str]:
    return [name for name, cls in STORES.items() if _importable(cls.requires)]


@pytest.fixture(params=sorted(FIXTURES))
def fixture(request):
    return request.param, FIXTURES[request.param]()


# ── 1. exactness ─────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("store_name", stores())
def test_a_bundle_round_trips_through_every_store_that_declares_its_kind(store_name, fixture, tmp_path):
    kind, bundle = fixture
    store = open_store(store_name)
    if KIND_OF[kind] not in store.kinds:
        pytest.skip(f"{store_name} declares it cannot hold a {KIND_OF[kind]} bundle, and refuses it loudly")
    path = tmp_path / ("data" + store.suffix)
    written = store.write(bundle, path)
    back = store.read(written)
    assert back.digest() == bundle.digest(), "the arrays or the manifest changed on the way through"
    assert back.manifest.model_dump(exclude={"digest"}) == bundle.manifest.model_dump(exclude={"digest"})
    for key, array in bundle.arrays.items():
        assert np.array_equal(back.arrays[key], array), f"array '{key}' came back different"
    report = store.verify(written)
    assert report["ok"], report["problems"]


@pytest.mark.parametrize("store_name", stores())
def test_read_refuses_a_container_edited_after_the_fact(store_name, tmp_path):
    """The digest is recomputed from the bytes on disk, so an edit is a refusal and not a repair."""
    store = open_store(store_name)
    bundle = grid_bundle()
    if "grid" not in store.kinds:
        pytest.skip(f"{store_name} refuses a grid bundle")
    path = store.write(bundle, tmp_path / ("tampered" + store.suffix))
    _tamper(store_name, path)
    assert store.verify(path)["ok"] is False
    with pytest.raises(ValueError, match="not intact"):
        store.read(path)


def _tamper(store_name: str, path) -> None:
    """Change one stored value the way a person would: open the container, edit, save."""
    if store_name == "bundle":
        with np.load(path / "arrays.npz", allow_pickle=False) as data:
            arrays = {k: data[k] for k in data.files}
        arrays["field:p"] = arrays["field:p"] + 1.0
        np.savez(path / "arrays.npz", **arrays)
    elif store_name == "hdf5":
        import h5py
        with h5py.File(path, "r+") as f:
            f["fields/p"][...] = f["fields/p"][...] + 1.0
    elif store_name == "zarr":
        import zarr
        root = zarr.open_group(str(path), mode="r+")
        root["fields/p"][...] = np.asarray(root["fields/p"][:]) + 1.0
    elif store_name == "vtk":
        import meshio
        mesh = meshio.read(str(path / "mesh.vtu"))
        mesh.point_data["p"] = mesh.point_data["p"] + 1.0
        mesh.write(str(path / "mesh.vtu"))
    elif store_name == "parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq
        table = pq.read_table(str(path))
        keys = table["key"].to_pylist()
        values = table["value"].to_pylist()
        values[keys.index("field:p")] += 1.0
        table = table.set_column(2, "value", pa.array(values, pa.float64()))
        pq.write_table(table, str(path))
    else:                                                        # pragma: no cover - a store added without a tamper
        raise AssertionError(f"no tamper for store '{store_name}'")


# ── 2. refusal ──────────────────────────────────────────────────────────────────────────────────────────────
def test_a_store_refuses_a_kind_it_cannot_hold_and_says_why(tmp_path):
    store = open_store("vtk")
    with pytest.raises(StoreLoss) as excinfo:
        store.write(table_bundle(), tmp_path / "table.vtk")
    assert excinfo.value.store == "vtk"
    assert excinfo.value.kind == "none"
    assert "mesh" in excinfo.value.reason
    assert "vtk cannot hold a 'none' bundle" in str(excinfo.value)


def test_every_store_declares_what_it_holds_and_what_others_can_read():
    for name, cls in STORES.items():
        store = cls()
        assert store.name == name
        assert store.kinds, f"{name} declares no mesh kinds"
        assert store.interoperable, f"{name} declares nothing a third-party reader can see"
        assert store.layout, f"{name} has no layout sentence"
        assert store.suffix or name == "bundle"


# ── 3. interoperability, checked with the other tool ────────────────────────────────────────────────────────
def test_hdf5_is_readable_with_plain_h5py(tmp_path):
    import h5py
    store = open_store("hdf5")
    store.write(grid_bundle(), tmp_path / "g.h5")
    with h5py.File(tmp_path / "g.h5", "r") as f:
        assert f["axes/x"].attrs["unit"] == "m"
        assert f["fields/p"].attrs["unit"] == "Pa"
        assert f["fields/p"].attrs["location"] == "nodal"
        assert f["fields/p"].shape == (8, 5)
        assert json.loads(f["bundle.json"][()])["provenance"]["license"] == "cc-by-4.0"


def test_zarr_is_readable_with_plain_zarr(tmp_path):
    import zarr
    store = open_store("zarr")
    store.write(series_bundle(), tmp_path / "s.zarr")
    root = zarr.open_group(str(tmp_path / "s.zarr"), mode="r")
    assert root["axes/t"].attrs["unit"] == "s"
    assert root["fields/u"].attrs["unit"] == "K"
    assert np.asarray(root["fields/u"][:]).shape == (6, 9)


def test_vtk_is_readable_with_plain_meshio(tmp_path):
    import meshio
    store = open_store("vtk")
    path = store.write(grid_bundle(), tmp_path / "g.vtk")
    mesh = meshio.read(str(path / "mesh.vtu"))
    assert len(mesh.points) == 40, "a 8x5 grid is 40 points"
    assert mesh.cells[0].type == "quad" and mesh.cells[0].data.shape[0] == 28
    assert np.allclose(mesh.point_data["p"].reshape(8, 5), grid_bundle().field_array("p"))


def test_parquet_is_readable_with_plain_pyarrow(tmp_path):
    pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    store = open_store("parquet")
    store.write(grid_bundle(), tmp_path / "g.parquet")
    table = pq.read_table(str(tmp_path / "g.parquet"))
    assert set(table.column_names) == {"key", "index", "value"}
    assert set(table["key"].to_pylist()) == {"axis:x", "axis:y", "field:p", "field:u"}
    assert b"pinneapple.bundle" in (table.schema.metadata or {})


def test_the_native_bundle_is_readable_with_json_and_numpy(tmp_path):
    store = open_store("bundle")
    path = store.write(grid_bundle(), tmp_path / "g.ppb")
    manifest = json.loads((path / "bundle.json").read_text(encoding="utf-8"))
    assert manifest["provenance"]["license"] == "cc-by-4.0"
    with np.load(path / "arrays.npz", allow_pickle=False) as data:
        assert data["field:p"].shape == (8, 5)


# ── 4. the registry ─────────────────────────────────────────────────────────────────────────────────────────
def test_store_for_picks_by_suffix_and_names_the_ones_it_knows(tmp_path):
    assert store_for(tmp_path / "a.h5").name == "hdf5"
    assert store_for("b.zarr").name == "zarr"
    assert store_for("c.parquet").name == "parquet"
    assert store_for("d.ppb").name == "bundle"
    with pytest.raises(KeyError, match="no store claims"):
        store_for("e.unknown")


def test_every_store_satisfies_the_interface():
    for cls in STORES.values():
        assert issubclass(cls, FieldStore)
