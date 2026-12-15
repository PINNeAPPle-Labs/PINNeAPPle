"""Read named simulation arrays without guessing units or field associations."""

from pathlib import Path

import numpy as np


def read_fields(path, *, fields, association="point"):
    """Map logical names to source array names; preserve source array shapes."""
    path = Path(path)
    if not fields:
        raise ValueError("Provide an explicit logical-to-source field mapping")
    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as source:
            result = {name: np.asarray(source[key]) for name, key in fields.items()}
    elif suffix in (".h5", ".hdf5"):
        try:
            import h5py
        except ImportError as exc:
            raise ImportError("HDF5 reading requires h5py") from exc
        with h5py.File(path, "r") as source:
            result = {name: np.asarray(source[key]) for name, key in fields.items()}
    elif suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise ImportError("Parquet reading requires pyarrow") from exc
        table = pq.read_table(path, columns=list(dict.fromkeys(fields.values())))
        result = {name: np.asarray(table[key].to_pylist()) for name, key in fields.items()}
    elif suffix == ".npy":
        if len(fields) != 1 or next(iter(fields.values())) != "@array":
            raise ValueError("NPY requires one field mapped to @array")
        result = {next(iter(fields)): np.load(path, allow_pickle=False)}
    elif suffix == ".csv":
        source = np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8", ndmin=1)
        result = {name: np.asarray(source[key]) for name, key in fields.items()}
    elif suffix in (".vtk", ".vtu"):
        try:
            import meshio
        except ImportError as exc:
            raise ImportError("VTK reading requires meshio") from exc
        mesh = meshio.read(path)
        if association != "point":
            raise ValueError("Only point-associated VTK fields are supported")
        result = {
            name: np.asarray(mesh.points if key == "@points" else mesh.point_data[key])
            for name, key in fields.items()
        }
    else:
        raise ValueError(f"Unsupported simulation format: {suffix}")
    for name, array in result.items():
        if not array.size or array.dtype.kind not in "iuf" or not np.isfinite(array).all():
            raise ValueError(f"Field {name!r} must contain finite real numeric data")
    return result


def read_case(case, *, fields, association="point"):
    """Read simulation fields while retaining the manifest's case identity."""
    return {
        "case_id": case.case_id,
        "geometry_id": case.geometry_id,
        "geometry": case.geometry,
        "simulation": case.simulation,
        "fields": read_fields(case.simulation, fields=fields, association=association),
    }
