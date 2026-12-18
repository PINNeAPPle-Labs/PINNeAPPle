"""``pp.dataset``: a physics dataset as one schema, and which formats this build can actually read.

``pinneapple_data.schema`` already defines the container — a bundle with a manifest (units, node/cell
location, licence, the SHA-256 of every input) and its arrays — and ``run_gates`` already checks it.
This module is the door onto that, and one thing more: :func:`formats`, which answers *which of the
formats the program names can this installation read* by looking for the reader, not by listing the
formats the project would like to support.

That distinction is the whole point. A table that says "HDF5: supported" while ``h5py`` is absent is a
promise the first user discovers is false. :func:`formats` reports what ``importlib`` finds, so the
answer is about this machine and this build.

    import pinneapple as pp

    pp.dataset.formats()["hdf5"]        # {'available': False, 'reader': 'h5py', ...}
    bundle = pp.dataset.PhysicsDataBundle(...)
    report = pp.dataset.run_gates(bundle)     # integrity, units, location, frame, provenance, ...

The formats are the ones the program names: NumPy, PyTorch, HDF5, Zarr, NetCDF, CSV, Parquet, XLSX,
VTK, VTU and OpenFOAM results. CSV and NumPy need nothing beyond the core dependencies; the rest each
name the package that would provide them.
"""

from __future__ import annotations

import importlib
import importlib.util
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # the names are resolved lazily below; this is what they are
    from pinneapple_data import DatasetInfo, DatasetRegistry, PhysicalSample
    from pinneapple_data.geometry_identity import GeometryIdentity, VariableMeshDataset
    from pinneapple_data.schema import AxisSpec, Field, PhysicsDataBundle, run_gates

__all__ = [
    "PhysicsDataBundle",
    "run_gates",
    "DatasetRegistry",
    "DatasetInfo",
    "PhysicalSample",
    "Field",
    "AxisSpec",
    "formats",
    # a dataset whose samples do not share one shape: the geometry is a property of the sample
    "GeometryIdentity",
    "VariableMeshDataset",
    "FieldSample",
    "FieldDataset",
]

_EXPORTS = {
    "PhysicsDataBundle": ("pinneapple_data.schema", "PhysicsDataBundle"),
    "run_gates": ("pinneapple_data.schema", "run_gates"),
    "DatasetRegistry": ("pinneapple_data", "DatasetRegistry"),
    "DatasetInfo": ("pinneapple_data", "DatasetInfo"),
    "PhysicalSample": ("pinneapple_data", "PhysicalSample"),
    "Field": ("pinneapple_data.schema", "Field"),
    "AxisSpec": ("pinneapple_data.schema", "AxisSpec"),
    "GeometryIdentity": ("pinneapple_data.geometry_identity", "GeometryIdentity"),
    "VariableMeshDataset": ("pinneapple_data.geometry_identity", "VariableMeshDataset"),
    "FieldSample": ("pinneapple_arena.fieldbench", "FieldSample"),
    "FieldDataset": ("pinneapple_arena.fieldbench", "FieldDataset"),
}

#: format -> the importable package that reads it, or ``""`` when the core dependencies already can.
#: ``numpy`` and ``csv`` are always there; everything else is a real dependency somebody has to install.
_FORMATS: dict[str, str] = {
    "numpy": "",
    "csv": "",
    "torch": "torch",
    "hdf5": "h5py",
    "zarr": "zarr",
    "netcdf": "netCDF4",
    "parquet": "pyarrow",
    "xlsx": "openpyxl",
    "vtk": "vtk",
    "vtu": "meshio",
    "openfoam": "",  # read by this library's own case reader, not by a third-party package
}


def formats() -> dict[str, dict[str, Any]]:
    """Which of the named formats this installation can read, measured rather than declared."""
    found: dict[str, dict[str, Any]] = {}
    for name, reader in _FORMATS.items():
        if not reader:
            found[name] = {
                "available": True,
                "reader": "pinneapple" if name == "openfoam" else "core",
            }
            continue
        available = importlib.util.find_spec(reader) is not None
        found[name] = {"available": available, "reader": reader}
    return found


def readable() -> list[str]:
    """The formats that can be read here, sorted."""
    return sorted(name for name, info in formats().items() if info["available"])


def unavailable() -> list[str]:
    """The formats the program names that this installation cannot read, sorted."""
    return sorted(name for name, info in formats().items() if not info["available"])


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attribute = _EXPORTS[name]
        value = getattr(importlib.import_module(module_name), attribute)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'pinneapple.dataset' has no attribute '{name}'")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
