"""``FieldStore``: one interface for reading and writing a :class:`PhysicsDataBundle` in five containers.

Why this exists
---------------
The same physics data arrives in very different containers -- a PDEBench HDF5 file, a Zarr store from The Well, a
folder of OpenFOAM fields, a parquet table of parametric results -- and until this module each container had its own
reader, its own idea of where the units live and its own way of losing the mesh. Four families of writer and reader
grew side by side (``serialization`` pickled blobs, ``zarr_store``, ``cae.dataset`` and ``cae.vtk_series``), and
nothing said they were meant to be equivalent, so a dataset moved from one to another arrived subtly poorer: an axis
in millimetres read as metres, a cell-centred field treated as nodal, a provenance section dropped on the way.

This module makes the container a parameter. A store is a class that writes a bundle and reads it back; every store
round-trips **exactly** (the digest is recomputed and checked, so "it loaded" and "it is the bundle that was written"
are the same statement), declares which mesh kinds it can hold, and declares which parts of the data a *third-party*
tool can see without this library.

What this is not
----------------
Not a converter between formats of the ecosystem (that path stays in :mod:`pinneapple_data.datasets`), not a
replacement for ``zarr_store`` (which serves the streaming ``PhysicalSample`` path), and not a chunked store: the
whole bundle is in memory, as it is everywhere else in ``pinneapple_data.schema``.

The contract, in three lines
-----------------------------
* :meth:`FieldStore.write` -- a bundle goes to ``path``; a kind the store cannot hold raises :class:`StoreLoss`
  naming the store, the kind and the reason, instead of writing something poorer;
* :meth:`FieldStore.read` -- the bundle comes back equal, digest verified; a container edited after the fact is
  refused, not repaired;
* :meth:`FieldStore.verify` -- the same check as ``read`` but returning the report, never raising, for a gate that
  wants to *record* that a file is broken.

Example
-------
    >>> import numpy as np
    >>> from pinneapple_data.schema import PhysicsDataBundle, Field, AxisSpec
    >>> from pinneapple_data.fieldstore import open_store
    >>> x, y = np.linspace(0, 1, 8), np.linspace(0, 1, 5)
    >>> p = np.add.outer(x, y)
    >>> b = PhysicsDataBundle.from_arrays(
    ...     {"axis:x": x, "axis:y": y, "field:p": p},
    ...     fields=[Field.from_array("p", p, unit="Pa", axes=("x", "y"))],
    ...     axes=[AxisSpec("x", "m"), AxisSpec("y", "m")],
    ...     source="a made-up pressure", license="cc-by-4.0")
    >>> back = open_store("hdf5").read(open_store("hdf5").write(b, "/tmp/pressure.h5"))
    >>> back.field_array("p").shape
    (8, 5)
"""
from __future__ import annotations

import abc
import json
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from .schema import PhysicsDataBundle
from .schema.bundle import MANIFEST_NAME
from .schema.models import BundleManifest

__all__ = [
    "Attribute",
    "MeshKind",
    "StoreLoss",
    "FieldStore",
    "BundleStore",
    "HDF5Store",
    "ZarrStore",
    "VTKStore",
    "ParquetStore",
    "STORES",
    "ALL_KINDS",
    "open_store",
    "store_for",
]

#: A part of a bundle a third-party tool can read **without this library**. Deliberately not "what survives the
#: round-trip": that is everything, by contract, and the interesting question is what a colleague with ParaView,
#: pandas, h5py or zarr can open.
Attribute = str
MeshKind = str

ALL_KINDS: frozenset[str] = frozenset({"grid", "unstructured", "point-cloud", "none"})

#: Where the manifest lives inside an HDF5 or Zarr container, and the key ``field_data`` would have used in VTK.
MANIFEST_KEY = "bundle.json"

#: Names used inside a VTK directory store.
VTK_MESH_NAME = "mesh.vtu"
VTK_ARRAYS_NAME = "arrays.npz"


class StoreLoss(RuntimeError):
    """A store was asked to hold a bundle it cannot hold faithfully.

    Raised instead of writing a poorer file: a container that silently drops the mesh, the exact axis coordinates or
    the provenance is how the same dataset ends up as three different datasets. The message names the store, the mesh
    kind and the reason, so the caller can pick a store that fits instead of debugging a lossy round-trip."""

    def __init__(self, store: str, kind: str, reason: str) -> None:
        self.store = store
        self.kind = kind
        self.reason = reason
        super().__init__(f"{store} cannot hold a '{kind}' bundle: {reason}")


class FieldStore(abc.ABC):
    """The interface: write a bundle, read it back, verify it. Subclasses are the containers.

    Every store guarantees the same two things, and they are what makes the container a parameter:

    * ``read(write(b))`` is the same bundle as ``b`` -- same arrays, same manifest, same digest;
    * a container whose bytes no longer match its digest is **refused**, with the problems named.

    A store also declares :attr:`kinds` (the mesh kinds it can hold) and :attr:`interoperable` (the parts a
    third-party reader can see). A refusal is loud: :class:`StoreLoss`."""

    name: ClassVar[str] = ""
    #: File suffix the store writes, for :func:`store_for`. A directory store names the directory.
    suffix: ClassVar[str] = ""
    kinds: ClassVar[frozenset[str]] = ALL_KINDS
    interoperable: ClassVar[frozenset[str]] = frozenset({"manifest"})
    #: What a person reading ``read()`` should know about the layout, in one sentence.
    layout: ClassVar[str] = ""
    #: The import the store needs, when it is an optional dependency (``"h5py"``, ``"zarr"``, ``"pyarrow"``).
    requires: ClassVar[str] = ""

    # ── public API ─────────────────────────────────────────────────────────────────────────────────────────
    def write(self, bundle: PhysicsDataBundle, path: str | Path) -> Path:
        """Write ``bundle`` to ``path`` and return the path written."""
        kind = bundle.manifest.mesh.kind
        if kind not in self.kinds:
            raise StoreLoss(self.name, kind, self._refusal(kind))
        return self._write(bundle, Path(path))

    def read(self, path: str | Path) -> PhysicsDataBundle:
        """Read the bundle back, refusing a container whose digest no longer matches."""
        bundle = self._read(Path(path))
        report = bundle.verify()
        if not report["ok"]:
            raise ValueError(f"{self.name} store at {path} is not intact: " + "; ".join(report["problems"]))
        return bundle

    def verify(self, path: str | Path) -> dict[str, Any]:
        """Check the container without raising: ``{"ok", "problems", "digest", "stored_digest", "store"}``."""
        try:
            report = self._read(Path(path)).verify()
        except Exception as exc:                                     # a container that will not open is not intact
            return {"ok": False, "problems": [f"{type(exc).__name__}: {exc}"], "digest": "",
                    "stored_digest": "", "store": self.name}
        report["store"] = self.name
        return report

    def describe(self) -> dict[str, Any]:
        """The store's declaration, as a record (the gate writes it; a reader of the docs reads it)."""
        return {"name": self.name, "suffix": self.suffix, "kinds": sorted(self.kinds),
                "interoperable": sorted(self.interoperable), "layout": self.layout,
                "requires": self.requires}

    # ── to implement ──────────────────────────────────────────────────────────────────────────────────────
    @abc.abstractmethod
    def _write(self, bundle: PhysicsDataBundle, path: Path) -> Path: ...

    @abc.abstractmethod
    def _read(self, path: Path) -> PhysicsDataBundle: ...

    def _refusal(self, kind: str) -> str:
        """Why ``kind`` is refused. The default states the kinds the store does accept, which is the useful part."""
        return f"it holds {sorted(self.kinds)}"


# ── shared helpers ────────────────────────────────────────────────────────────────────────────────────────────
def _manifest_for(bundle: PhysicsDataBundle) -> BundleManifest:
    """The manifest with its digest filled in, leaving the caller's bundle untouched.

    The digest covers the manifest *without* the digest field (``content_json`` excludes it, along with the
    provenance timestamp), so filling it here cannot change the value it is being compared with -- which is why
    writing a store from a fresh bundle is safe."""
    return bundle.manifest.model_copy(update={"digest": bundle.digest()})


def _manifest_json(manifest: BundleManifest) -> str:
    return json.dumps(manifest.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)


def _rebuild(manifest_text: str, arrays: dict[str, np.ndarray]) -> PhysicsDataBundle:
    return PhysicsDataBundle(manifest=BundleManifest.model_validate_json(manifest_text), arrays=arrays)


def _group_key(key: str) -> tuple[str, str]:
    """``"axis:x"`` -> ``("axes", "x")``; anything else (mesh connectivity, parameters) goes under ``mesh``."""
    head, _, tail = key.partition(":")
    if head == "axis":
        return "axes", tail
    if head == "field":
        return "fields", tail
    return "mesh", key.replace(":", "__")


def _attributes_of(manifest: BundleManifest, key: str) -> dict[str, Any]:
    """The attributes a third-party reader wants on one array: the unit above all, and what it is."""
    group, name = _group_key(key)
    if group == "axes" and name in manifest.mesh.axis_names:
        axis = manifest.mesh.axis(name)
        return {"unit": axis.unit, "role": "axis"}
    if group == "fields" and name in manifest.fields:
        field = manifest.fields.get(name)
        return {"unit": field.unit, "role": "field", "location": field.location,
                "components": list(field.components), "axes": list(field.axes)}
    return {"role": "mesh"}


class BundleStore(FieldStore):
    """The native container: a directory with ``bundle.json`` and ``arrays.npz``.

    Its arrays are plain ``.npy`` members and its manifest is plain JSON, so ``numpy`` and ``json`` -- nothing from
    this library -- are enough to read the metadata. This is the store to choose when the data stays inside
    PINNeAPPle; the others exist for when it has to leave."""

    name = "bundle"
    suffix = ".ppb"
    interoperable = frozenset({"manifest", "arrays"})
    layout = "a directory with bundle.json (sorted JSON) and arrays.npz (one .npy per key)"

    def _write(self, bundle: PhysicsDataBundle, path: Path) -> Path:
        return bundle.save(path)

    def _read(self, path: Path) -> PhysicsDataBundle:
        return PhysicsDataBundle.load(path, verify_digest=False)


class HDF5Store(FieldStore):
    """One HDF5 file: ``/axes/<name>``, ``/fields/<name>``, ``/mesh/<key>`` and the manifest at ``/bundle.json``.

    The unit of every axis and field is written as a dataset attribute (``unit``), so an ``h5py`` one-liner answers
    "what is this in" without the manifest -- and ParaView, Silo and the rest read the arrays the way they read any
    HDF5. Cell-centred values keep ``location="cell"`` on the dataset, which is the difference between a pressure and
    a half-cell shift."""

    name = "hdf5"
    suffix = ".h5"
    interoperable = frozenset({"manifest", "axes", "fields", "mesh", "units"})
    requires = "h5py"
    layout = "one .h5 file: /axes/<name>, /fields/<name>, /mesh/<key>, manifest JSON at /bundle.json"

    def _write(self, bundle: PhysicsDataBundle, path: Path) -> Path:
        import h5py

        manifest = _manifest_for(bundle)
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as f:
            f.attrs["pinneapple.schema"] = manifest.MODEL
            f.attrs["pinneapple.digest"] = manifest.digest
            f.create_dataset(MANIFEST_KEY, data=manifest.model_dump_json())
            for key in sorted(bundle.arrays):
                group, name = _group_key(key)
                ds = f.create_dataset(f"{group}/{name}", data=np.ascontiguousarray(bundle.arrays[key]))
                for attr, value in _attributes_of(manifest, key).items():
                    ds.attrs[attr] = value
        return path

    def _read(self, path: Path) -> PhysicsDataBundle:
        import h5py

        arrays: dict[str, np.ndarray] = {}
        with h5py.File(path, "r") as f:
            manifest_text = f[MANIFEST_KEY][()]
            if isinstance(manifest_text, bytes):
                manifest_text = manifest_text.decode("utf-8")
            for group, prefix in (("axes", "axis"), ("fields", "field")):
                if group not in f:
                    continue
                for name, ds in f[group].items():
                    arrays[f"{prefix}:{name}"] = ds[()]
            for name, ds in f.get("mesh", {}).items():
                arrays[name.replace("__", ":")] = ds[()]
        return _rebuild(manifest_text, arrays)


class ZarrStore(FieldStore):
    """One Zarr group: the same layout as :class:`HDF5Store`, with the manifest in the group attributes.

    Zarr is the container for data that does not fit in memory; the bundle interface still holds because the arrays
    are read whole here. What the layout buys is a directory another Zarr reader opens without this library -- and
    ``unit`` on every axis and field array, which the streaming store in :mod:`pinneapple_data.zarr_store` does not
    write (its ``coords`` group stays empty)."""

    name = "zarr"
    suffix = ".zarr"
    interoperable = frozenset({"manifest", "axes", "fields", "mesh", "units"})
    requires = "zarr"
    layout = "one .zarr group: axes/<name>, fields/<name>, mesh/<key>, manifest in the group attributes"

    def _write(self, bundle: PhysicsDataBundle, path: Path) -> Path:
        import zarr

        manifest = _manifest_for(bundle)
        root = zarr.open_group(str(path), mode="w")
        root.attrs["pinneapple.schema"] = manifest.MODEL
        root.attrs["pinneapple.digest"] = manifest.digest
        root.attrs[MANIFEST_KEY] = _manifest_json(manifest)
        for key in sorted(bundle.arrays):
            group, name = _group_key(key)
            array = root.create_array(f"{group}/{name}", data=np.ascontiguousarray(bundle.arrays[key]))
            for attr, value in _attributes_of(manifest, key).items():
                array.attrs[attr] = value
        return path

    def _read(self, path: Path) -> PhysicsDataBundle:
        import zarr

        root = zarr.open_group(str(path), mode="r")
        manifest_text = root.attrs[MANIFEST_KEY]
        if isinstance(manifest_text, bytes):                                # zarr 2 hands back bytes
            manifest_text = manifest_text.decode("utf-8")
        arrays: dict[str, np.ndarray] = {}
        for group, prefix in (("axes", "axis"), ("fields", "field")):
            if group not in root:
                continue
            for name in root[group].keys():
                arrays[f"{prefix}:{name.split('/')[-1]}"] = np.asarray(root[f"{group}/{name}"][:])
        if "mesh" in root:
            for name in root["mesh"].keys():
                arrays[name.replace("__", ":")] = np.asarray(root[f"mesh/{name}"][:])
        return _rebuild(manifest_text, arrays)


class VTKStore(FieldStore):
    """A directory holding ``mesh.vtu`` next to ``bundle.json`` and ``arrays.npz``.

    The point of this store is the file a colleague opens in ParaView: real points, real cells, and every field whose
    values sit one-to-one on the nodes or the cell centres as ``point_data``/``cell_data`` with its unit. Everything
    else -- axis coordinates, time series of a whole field, connectivity of a mesh that VTK stores differently -- goes
    into the sidecar ``arrays.npz``, so the round-trip stays exact and nothing is silently dropped.

    VTK cannot hold a bundle with no mesh at all (``kind="none"``); that is what :class:`ParquetStore` is for."""

    name = "vtk"
    suffix = ".vtk"
    interoperable = frozenset({"mesh", "fields"})
    requires = "meshio"
    kinds = frozenset({"grid", "unstructured", "point-cloud"})
    layout = "a directory: mesh.vtu (geometry, node/cell fields) + bundle.json + arrays.npz (the rest)"

    def _refusal(self, kind: str) -> str:
        return ("VTK is a mesh container and a table has no mesh to draw; use the parquet store for a table")

    def _write(self, bundle: PhysicsDataBundle, path: Path) -> Path:
        import meshio

        manifest = _manifest_for(bundle)
        path.mkdir(parents=True, exist_ok=True)
        points, cells = _vtk_geometry(bundle)
        point_data, cell_data, consumed = _vtk_channels(bundle, points, cells)
        mesh = meshio.Mesh(points, cells, point_data=point_data, cell_data=cell_data)
        mesh.write(str(path / VTK_MESH_NAME))
        (path / MANIFEST_NAME).write_text(_manifest_json(manifest) + "\n", encoding="utf-8")
        leftover = {k: v for k, v in bundle.arrays.items() if k not in consumed}
        with open(path / VTK_ARRAYS_NAME, "wb") as fh:
            np.savez_compressed(fh, **leftover)
        return path

    def _read(self, path: Path) -> PhysicsDataBundle:
        manifest_text = (path / MANIFEST_NAME).read_text(encoding="utf-8")
        manifest = BundleManifest.model_validate_json(manifest_text)
        expected = {ref.key: tuple(ref.shape) for ref in _referenced(manifest)}
        arrays: dict[str, np.ndarray] = {}
        sidecar = path / VTK_ARRAYS_NAME
        if sidecar.exists():
            with np.load(sidecar, allow_pickle=False) as data:
                arrays = {k: data[k] for k in data.files}
        # Whatever the mesh file already carries is used only where the sidecar does not have it, and only when the
        # shape is the one the manifest recorded: a vector that VTK padded to three components must not overwrite
        # the exact two-component array the sidecar kept.
        import meshio
        if (path / VTK_MESH_NAME).exists():
            mesh = meshio.read(str(path / VTK_MESH_NAME))
            for name, values in mesh.point_data.items():
                key = f"field:{name}"
                if key in arrays or key not in expected:
                    continue
                raw = np.asarray(values)
                want = expected[key]
                if raw.shape != want and raw.size == int(np.prod(want)):
                    raw = raw.reshape(want)
                if raw.shape == want:
                    arrays[key] = raw
            for name, blocks in mesh.cell_data.items():
                key = f"field:{name}"
                for block in blocks:
                    if key not in arrays and tuple(np.asarray(block).shape) == expected.get(key):
                        arrays[key] = np.asarray(block)
                        break
        return _rebuild(manifest_text, {k: v for k, v in arrays.items() if k in expected})


class ParquetStore(FieldStore):
    """One parquet file: the arrays as a **long** table (``key``, ``index``, ``value``) plus the manifest.

    Long, not wide, on purpose: a bundle holds arrays of different ranks and a wide table would have to invent an
    index column per rank. Every array is flattened with its flat index and the manifest keeps the shapes and dtypes,
    so ``read`` rebuilds them exactly -- and a pandas user gets the tidy table they would have written anyway.

    Values travel as ``float64``; an integer array comes back as the dtype the manifest says, which is exact for
    integers a float64 can hold (< 2**53) and is the reason a connectivity array is verified rather than assumed."""

    name = "parquet"
    suffix = ".parquet"
    interoperable = frozenset({"manifest", "arrays"})
    requires = "pyarrow"
    layout = "one .parquet file: columns (key, index, value) + the manifest in the schema metadata"

    def _write(self, bundle: PhysicsDataBundle, path: Path) -> Path:
        import pyarrow as pa
        import pyarrow.parquet as pq

        manifest = _manifest_for(bundle)
        keys: list[str] = []
        index: list[int] = []
        value: list[float] = []
        for key in sorted(bundle.arrays):
            flat = np.asarray(bundle.arrays[key], dtype=np.float64).reshape(-1)
            keys.extend([key] * flat.size)
            index.extend(range(flat.size))
            value.extend(flat.tolist())
        table = pa.table({"key": pa.array(keys, pa.string()),
                          "index": pa.array(index, pa.int64()),
                          "value": pa.array(value, pa.float64())})
        metadata = dict(table.schema.metadata or {})
        metadata[b"pinneapple.bundle"] = _manifest_json(manifest).encode("utf-8")
        metadata[b"pinneapple.digest"] = manifest.digest.encode("utf-8")
        table = table.replace_schema_metadata(metadata)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, str(path), compression="zstd")
        return path

    def _read(self, path: Path) -> PhysicsDataBundle:
        import pyarrow.parquet as pq

        table = pq.read_table(str(path))
        manifest_text = (table.schema.metadata or {})[b"pinneapple.bundle"].decode("utf-8")
        manifest = BundleManifest.model_validate_json(manifest_text)
        shapes = {ref.key: tuple(ref.shape) for ref in _referenced(manifest)}
        by_key: dict[str, list[float]] = {}
        for key, _index, value in zip(table["key"].to_pylist(), table["index"].to_pylist(),
                                      table["value"].to_pylist(), strict=True):
            by_key.setdefault(key, []).append(value)
        arrays: dict[str, np.ndarray] = {}
        for key, values in by_key.items():
            # the shape is the manifest's, not the table's: the long format carries the flat index on purpose
            arrays[key] = np.asarray(values, dtype=_dtype_of(manifest, key)).reshape(shapes[key])
        return _rebuild(manifest_text, arrays)


# ── VTK geometry and channels ─────────────────────────────────────────────────────────────────────────────────
def _vtk_geometry(bundle: PhysicsDataBundle) -> tuple[np.ndarray, list[tuple[str, np.ndarray]]]:
    """Points and cells for a bundle, as VTK knows them."""
    mesh = bundle.manifest.mesh
    if mesh.kind == "point-cloud":
        nodes = bundle.array(mesh.nodes.key) if mesh.nodes is not None else np.zeros((0, 3))
        points = np.zeros((len(nodes), 3))
        points[:, : nodes.shape[1]] = nodes
        return points, [("vertex", np.arange(len(nodes), dtype=np.int64).reshape(-1, 1))]
    if mesh.kind == "unstructured":
        nodes = bundle.array(mesh.nodes.key)
        points = np.zeros((nodes.shape[0], 3))
        points[:, : nodes.shape[1]] = nodes
        cells = [(mesh.cell_types[0] if mesh.cell_types else "triangle", bundle.array(mesh.cells.key))]
        return points, cells
    return _grid_geometry(bundle)


def _grid_geometry(bundle: PhysicsDataBundle) -> tuple[np.ndarray, list[tuple[str, np.ndarray]]]:
    """A structured grid as points plus quad/hex/line cells, in C order (last axis fastest).

    The time axis is not a spatial one: it is dropped here and kept in the sidecar, which is why a time series of a
    whole field does not become a grid of ``n_t × n_x`` points with a meaningless picture attached."""
    coords = [bundle.axis_array(ax) for ax in _spatial_axes(bundle)]
    if not coords:
        return np.zeros((0, 3)), [("vertex", np.zeros((0, 1), dtype=np.int64))]
    shape = tuple(len(c) for c in coords)
    index = np.arange(int(np.prod(shape))).reshape(shape)
    grid = np.stack(np.meshgrid(*coords, indexing="ij"), axis=-1).reshape(-1, len(coords))
    points = np.zeros((grid.shape[0], 3))
    points[:, : grid.shape[1]] = grid
    dim = len(shape)
    if dim == 1:
        return points, [("line", np.stack([index[:-1], index[1:]], axis=-1))]
    if dim == 2:
        a, b = index[:-1, :-1], index[1:, :-1]
        c, d = index[1:, 1:], index[:-1, 1:]
        quads = np.stack([a, b, c, d], axis=-1).reshape(-1, 4)
        return points, [("quad", quads)]
    a = index[:-1, :-1, :-1]
    quads = np.stack([a, index[1:, :-1, :-1], index[1:, 1:, :-1], index[:-1, 1:, :-1]], axis=-1)
    top = np.stack([a + shape[1] * shape[2], index[1:, :-1, :-1] + shape[1] * shape[2],
                    index[1:, 1:, :-1] + shape[1] * shape[2], index[:-1, 1:, :-1] + shape[1] * shape[2]], axis=-1)
    hexes = np.concatenate([quads.reshape(-1, 4), top.reshape(-1, 4)], axis=-1).reshape(-1, 8)
    return points, [("hexahedron", hexes)]


def _vtk_channels(bundle: PhysicsDataBundle, points: np.ndarray,
                  cells: list[tuple[str, np.ndarray]]) -> tuple[dict[str, Any], dict[str, list], set[str]]:
    """The fields that sit one-to-one on the points or the cells, and the keys they came from.

    A structured field arrives shaped of its axes (``(n_x, n_y)``); it is flattened in C order onto the points, which
    is the same order :func:`_grid_geometry` numbered them in, and the manifest's ``ArrayRef`` shape is what puts it
    back on the way in. Everything else -- a time series of a whole field, mesh connectivity -- stays in the sidecar,
    where it is kept exactly instead of being squeezed into a shape it does not have."""
    n_points, n_cells = len(points), len(cells[0][1]) if cells else 0
    grid_shape = tuple(len(bundle.axis_array(ax)) for ax in _spatial_axes(bundle))
    point_data: dict[str, Any] = {}
    cell_data: dict[str, list] = {}
    consumed: set[str] = set()
    for field in bundle.manifest.fields.variables:
        values = np.asarray(bundle.array(field.data.key))
        flat = _flatten_onto_points(values, grid_shape)
        if flat is not None and len(flat) == n_points:
            point_data[field.name] = flat
            consumed.add(field.data.key)
            continue
        body = values.shape[:-1] if field.is_vector else values.shape
        if len(body) == 1 and body[0] == (n_points if field.location == "nodal" else n_cells):
            if field.location == "nodal":
                point_data[field.name] = values
            else:
                cell_data.setdefault(field.name, []).append(values)
            consumed.add(field.data.key)
    return point_data, cell_data, consumed


def _spatial_axes(bundle: PhysicsDataBundle) -> list[str]:
    """The axes VTK can draw: the time axis is not one of them."""
    mesh = bundle.manifest.mesh
    return [ax for ax in mesh.axis_names if ax != "t"][: max(mesh.dimension, 1)]


def _flatten_onto_points(values: np.ndarray, grid_shape: tuple[int, ...]) -> np.ndarray | None:
    """``(n_x, n_y)`` and ``(n_x, n_y, n_components)`` -> one row per point, or ``None`` if it is not on the grid."""
    if not grid_shape:
        return None
    k = len(grid_shape)
    if tuple(values.shape[:k]) != tuple(grid_shape):
        return None
    return values.reshape((int(np.prod(grid_shape)),) + tuple(values.shape[k:]))


def _referenced(manifest: BundleManifest) -> list:
    """Every ``ArrayRef`` the manifest points at -- the set of arrays a bundle is required to carry."""
    refs = []
    for ax in manifest.mesh.axes:
        if ax.data is not None:
            refs.append(ax.data)
    for f in manifest.fields.variables:
        refs.append(f.data)
    for ref in (manifest.mesh.nodes, manifest.mesh.cells):
        if ref is not None:
            refs.append(ref)
    for block in manifest.mesh.blocks:
        refs.append(block.data)
    if manifest.mesh.poly is not None:
        poly = manifest.mesh.poly
        refs.extend([poly.face_nodes, poly.face_offsets, poly.owner, poly.neighbour])
    return refs


def _dtype_of(manifest: BundleManifest, key: str) -> str:
    for ref in _referenced(manifest):
        if ref.key == key:
            return ref.dtype
    return "float64"


# ── registry ─────────────────────────────────────────────────────────────────────────────────────────────────
STORES: dict[str, type[FieldStore]] = {
    "bundle": BundleStore,
    "hdf5": HDF5Store,
    "zarr": ZarrStore,
    "vtk": VTKStore,
    "parquet": ParquetStore,
}

#: Suffix -> store name, longest first so ``.zarr`` is not shadowed by a shorter suffix.
_BY_SUFFIX: dict[str, str] = {cls.suffix: name for name, cls in STORES.items() if cls.suffix}


def open_store(name: str) -> FieldStore:
    """The store called ``name`` (``"bundle"``, ``"hdf5"``, ``"zarr"``, ``"vtk"``, ``"parquet"``)."""
    try:
        return STORES[name]()
    except KeyError:
        raise KeyError(f"no store named '{name}'; the stores are {sorted(STORES)}") from None


def store_for(path: str | Path) -> FieldStore:
    """The store whose suffix matches ``path`` -- the way a caller with a filename and no opinion picks one."""
    text = str(path)
    for suffix, name in sorted(_BY_SUFFIX.items(), key=lambda kv: -len(kv[0])):
        if text.endswith(suffix):
            return open_store(name)
    raise KeyError(f"no store claims '{text}'; name one of {sorted(STORES)} or use a suffix from "
                   f"{sorted(_BY_SUFFIX)}")
