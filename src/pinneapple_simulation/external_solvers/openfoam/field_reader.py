"""OpenFOAM field extraction → UPD PhysicalSample.

Moved from pinneapple_geom/io/openfoam.py: field reading is a data concern,
not a geometry concern, and requires pinneapple_data imports.

Internal-field parsing is delegated to ``binary_reader.read_internal_field``,
which handles both ASCII and binary FoamFiles (detected per-file from each
file's own header, since a case's declared ``writeFormat`` and an
individual field file's actual format can differ -- e.g. a hand-written
initial condition is commonly ASCII even when the solver writes binary for
every later time). This replaced an ASCII-only regex parser that raised or
silently mis-parsed on any binary-format field, which is the OpenFOAM
default for most real cases.

When ``constant/polyMesh`` is present, cell centers/sizes are now
reconstructed directly from the mesh (``mesh_reader.load_mesh``) instead of
requiring the case to have been run with ``writeCellCentres`` -- and the
returned ``PhysicalSample`` is tagged ``domain={"type": "mesh"}`` with a
proper ``geometry`` object (a ``.nodes`` array), not ``{"type": "grid"}``.
The previous "grid" tag was wrong for finite-volume cell data (an
unstructured point cloud, not a structured grid) and broke
``pinneapple_data.dataloaders.build_physical_sample_dataloader``'s own
grid-vs-mesh branch, which expects an ``xr.Dataset`` on the grid path and
never got one from this function.

Post-processing (one field, one instant) is here too: ``available_times``,
``latest_time`` and ``field_statistics`` read the internal field of a case
-- ASCII or binary, whichever each file says it is -- and return the
minimum, maximum, mean and standard deviation over the cells, with the
magnitude of a vector field.
"""
from __future__ import annotations

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from . import binary_reader as _bin
from . import mesh_reader as _mesh


def _latest_time_dir(case_dir: str) -> str:
    times = []
    for p in os.listdir(case_dir):
        try:
            float(p)
            times.append(p)
        except Exception:
            pass
    if not times:
        raise FileNotFoundError("No time directories found in OpenFOAM case.")
    return os.path.join(case_dir, sorted(times, key=float)[-1])


# --------------------------------------------------------------------------- post-processing of one case

@dataclass(frozen=True)
class FieldStatistics:
    """Minimum, maximum, mean and standard deviation of one field at one instant, over the cells.

    For a vector field the four numbers are those of the cell magnitudes ``|u|`` (units of the field);
    ``n_components`` still says how many components the field has. The standard deviation is the
    population one (``ddof=0``), i.e. over the cells of that instant, not an estimate from a sample.

    Attributes
    ----------
    field, time : the field read and the instant it was read at (in the case's time unit, s).
    kind, n_components : ``"scalar"`` or ``"vector"``, and the number of components (3 for a vector).
    n_cells : cells the field has, when the mesh says so (``None`` for a uniform field in a case whose
        ``constant/polyMesh/owner`` could not be read -- the statistics are the same either way).
    minimum, maximum, mean, std : the statistics, in the field's own units (no conversion).
    """

    field: str
    time: float
    kind: str
    n_components: int
    n_cells: int | None
    minimum: float
    maximum: float
    mean: float
    std: float

    def as_dict(self) -> dict:
        """The statistics as a plain dict (``json.dump``-able)."""
        return {"field": self.field, "time": self.time, "kind": self.kind,
                "n_components": self.n_components, "n_cells": self.n_cells,
                "min": self.minimum, "max": self.maximum, "mean": self.mean, "std": self.std}


def _time_dirs(case_dir: str | Path) -> dict[float, Path]:
    """The time directories of a case, mapped from their value (``0.1``) to their path."""
    root = Path(case_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a directory")
    out: dict[float, Path] = {}
    for p in root.iterdir():
        if p.is_dir():
            try:
                out[float(p.name)] = p
            except ValueError:
                pass
    return out


def available_times(case_dir: str | Path) -> tuple[float, ...]:
    """The instants a case has written, ascending.

    Parameters
    ----------
    case_dir : path
        Case root; its sub-directories named by a number are the instants (``0``, ``0.1``, ``1``).

    Returns
    -------
    tuple[float, ...]
        The instants in the case's time unit (s for OpenFOAM), ascending; empty when it has none yet.

    Examples
    --------
    >>> available_times("mycase")            # doctest: +SKIP
    (0.0, 0.1, 0.2)
    """
    return tuple(sorted(_time_dirs(case_dir)))


def latest_time(case_dir: str | Path) -> float:
    """The last instant a case wrote -- what a finished run's results are read at.

    Raises ``FileNotFoundError`` when the case has no time directory at all.
    """
    times = available_times(case_dir)
    if not times:
        raise FileNotFoundError(f"{case_dir} has no time directory (nothing written yet)")
    return times[-1]


def _cell_count(case_dir: str | Path) -> int | None:
    """Cells in ``constant/polyMesh/owner`` (binary or ASCII), or ``None`` when it cannot be read."""
    path = Path(case_dir) / "constant" / "polyMesh" / "owner"
    if not path.is_file():
        return None
    data = path.read_bytes()
    try:
        return int(_bin.read_label_list(data, str(path)).size)
    except (NotImplementedError, ValueError):
        pass
    try:                                     # ASCII: the body is "<count>\n(<one label per face>)"
        m = re.match(rb"\s*(\d+)", data[_bin.read_header(data).body_start:])
    except ValueError:
        return None
    return int(m.group(1)) if m else None


def field_statistics(case_dir: str | Path, field: str, time: float | str | None = None) -> FieldStatistics:
    """Minimum, maximum, mean and standard deviation of one cell field at one instant.

    Reads the ``internalField`` of ``<case_dir>/<time>/<field>`` -- ASCII or binary, whichever that file's
    own header says, uniform or not -- and reduces it over the cells. A vector field is reduced through its
    magnitude ``|u|``; a scalar field directly. Nothing is converted: the numbers are in the field's own
    units, the ones its ``dimensions`` entry declares.

    Parameters
    ----------
    case_dir : path
        Case root (the folder holding ``system/controlDict`` and the time directories).
    field : str
        Field name as it is written in the time directory, e.g. ``"p"`` or ``"U"``.
    time : float or str, optional
        Instant to read, e.g. ``0.5`` or ``"0.5"``. ``None`` (the default) reads the last instant the case
        wrote (:func:`latest_time`).

    Returns
    -------
    FieldStatistics
        The four statistics, the kind of field, its cell count and the instant read.

    Raises
    ------
    FileNotFoundError
        The case has no such time directory, or that instant has no such field (the message lists the
        fields it does have).

    Examples
    --------
    >>> s = field_statistics("channel", "p")          # doctest: +SKIP
    >>> s.maximum - s.minimum, s.mean                  # doctest: +SKIP
    (0.3, 0.15)
    """
    import numpy as np

    times = _time_dirs(case_dir)
    if time is None:
        if not times:
            raise FileNotFoundError(f"{case_dir} has no time directory (nothing written yet)")
        t = max(times)
    else:
        t = float(time)
        if t not in times:
            raise FileNotFoundError(f"{case_dir} has no time directory {time!r}; it has {sorted(times)}")
    path = times[t] / field
    if not path.is_file():
        have = sorted(p.name for p in times[t].iterdir() if p.is_file())
        raise FileNotFoundError(f"{case_dir} has no field {field!r} at t={t:g}: it has {have}")

    values, is_uniform, n_components = _bin.read_internal_field(path.read_bytes(), str(path))
    if values.size == 0:
        raise ValueError(f"{path} holds no values")
    # A vector is reduced through its magnitude; a uniform field is one vector, not one per cell.
    x = (values.reshape(-1) if n_components == 1
         else np.sqrt((values.reshape(-1, n_components) ** 2).sum(axis=1)))
    return FieldStatistics(
        field=field,
        time=t,
        kind="scalar" if n_components == 1 else "vector",
        n_components=n_components,
        n_cells=int(values.shape[0]) if not is_uniform else _cell_count(case_dir),
        minimum=float(x.min()),
        maximum=float(x.max()),
        mean=float(x.mean()),
        std=float(x.std()),
    )


def _read_internal_field(path: str, n_cells_hint: int = None):
    """Read one field file's ``internalField`` (ASCII or binary, whichever
    that file's own header says) and return a torch tensor. ``n_cells_hint``
    broadcasts a uniform value to the mesh's actual cell count when known
    (from a reconstructed polyMesh); without it a uniform field stays a
    length-1/length-k tensor, as before this function gained mesh support.
    """
    import numpy as np
    import torch

    with open(path, "rb") as f:
        data = f.read()
    arr, is_uniform, n_components = _bin.read_internal_field(data, path)
    if is_uniform and n_cells_hint:
        if n_components == 1:
            arr = np.full((n_cells_hint,), arr[0], dtype=arr.dtype)
        else:
            arr = np.tile(arr[None, :], (n_cells_hint, 1))
    return torch.as_tensor(arr, dtype=torch.float32)


def openfoam_case_to_upd(
    case_dir: str,
    *,
    time: str | None = None,
    fields: Sequence[str] = ("p", "U"),
):
    """Read OpenFOAM internalField data and package as a UPD PhysicalSample.

    Parameters
    ----------
    case_dir : path to the OpenFOAM case directory
    time : time directory name; uses latest if None
    fields : field names to extract (must exist in the time directory)

    Returns
    -------
    PhysicalSample with fields dict and provenance metadata. ``domain`` is
    ``{"type": "mesh", ...}`` with a populated ``geometry.nodes`` when
    ``constant/polyMesh`` is present (the common case, and now readable
    whether it is ASCII or binary); it falls back to the previous
    ``{"type": "grid", "coords": {...}}`` shape (populated only if a ``C``
    cell-centers field exists) when no polyMesh is found, unchanged from
    before for callers relying on that path.
    """
    import torch

    from pinneapple_data.physical_sample import PhysicalSample

    tdir = os.path.join(case_dir, time) if time else _latest_time_dir(case_dir)
    time_dir_name = time or os.path.basename(tdir)

    mesh = None
    polymesh_dir = os.path.join(case_dir, "constant", "polyMesh")
    if os.path.isdir(polymesh_dir) and all(
        os.path.exists(os.path.join(polymesh_dir, f)) for f in ("points", "owner", "neighbour", "faces")
    ):
        try:
            mesh = _mesh.load_mesh(case_dir)
        except Exception:
            mesh = None  # fall back to the C-field / no-coords path below

    n_cells_hint = mesh.nodes.shape[0] if mesh is not None else None
    out_fields: dict[str, torch.Tensor] = {}
    for f in fields:
        path = os.path.join(tdir, f)
        if os.path.exists(path):
            out_fields[f] = _read_internal_field(path, n_cells_hint=n_cells_hint)

    try:
        t_value = float(time_dir_name)
    except ValueError:
        t_value = None

    if mesh is not None:
        n_cells = mesh.nodes.shape[0]
        state = {k: v.numpy() for k, v in out_fields.items()}
        if t_value is not None:
            import numpy as np
            state["_time"] = np.full((n_cells,), t_value, dtype=np.float32)
        return PhysicalSample(
            state=state,
            geometry=mesh,
            domain={"type": "mesh", "n_cells": n_cells},
            provenance={
                "version": "0.1",
                "physics_domain": "cfd",
                "source": "openfoam",
                "case_dir": os.path.abspath(case_dir),
                "time_dir": time_dir_name,
                "mesh_source": "constant/polyMesh (binary_reader/mesh_reader)",
            },
            schema={"units": {}},
        )

    # No polyMesh found: fall back to the original C-field-or-nothing path.
    coords: dict[str, torch.Tensor] = {}
    c_path = os.path.join(tdir, "C")
    n_cells = next((v.shape[0] for v in out_fields.values() if v.ndim >= 1), None)
    if os.path.exists(c_path):
        centers = _read_internal_field(c_path)
        if centers.ndim == 2 and centers.shape[1] == 3:
            coords["x"] = centers[:, 0]
            coords["y"] = centers[:, 1]
            coords["z"] = centers[:, 2]
            n_cells = centers.shape[0]

    if t_value is not None:
        coords["time"] = (
            torch.full((n_cells,), t_value, dtype=torch.float32)
            if n_cells
            else torch.tensor([t_value], dtype=torch.float32)
        )

    return PhysicalSample(
        state=out_fields,
        domain={"type": "grid", "coords": coords},
        provenance={
            "version": "0.1",
            "physics_domain": "cfd",
            "source": "openfoam",
            "case_dir": os.path.abspath(case_dir),
            "time_dir": time_dir_name,
        },
        schema={"units": {}},
    )
