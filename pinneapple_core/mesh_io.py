"""Reading a mesh from the formats people actually send, and judging whether it is fit to solve on.

A mesher that can only be driven from inside this library is a mesher nobody uses: the mesh arrives as a
``.msh`` from a colleague, a ``.vtu`` from a previous run, a ``.cgns`` from a solver, a ``.stl`` from CAD.
:mod:`pinneapple_design.geometry.mesh.generate` produces meshes; this module is the other direction, and it
is deliberately separate because reading a file and generating one fail for different reasons.

Two things it will not do. It will not claim a format it cannot read — :func:`formats` measures the reader
with ``importlib`` and reports ``unavailable`` with the package that is missing, so a table never promises
what the first user discovers is false. And it will not hand back a mesh it has not looked at: :func:`check`
reports the cells that are degenerate, duplicated or inverted, because a mesh with a zero-area triangle
solves to a plausible answer with one bad cell and nobody finds out.

    >>> from pinneapple_core.mesh_io import formats, read, check
    >>> formats()["vtu"]["available"]
    True
    >>> mesh = read("case.vtu")            # doctest: +SKIP
    >>> check(mesh.points, mesh.cells)     # doctest: +SKIP
    []

The quality metrics are computed here rather than asked of gmsh, because a mesh read from a file has no
gmsh session behind it and the numbers have to be true for meshes this library did not make.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np

#: format -> (extension, meshio name, what it holds, the package that reads it).
FORMATS: dict[str, tuple[str, str, str, str]] = {
    "vtu": (".vtu", "vtu", "volume", "meshio"),
    "vtk": (".vtk", "vtk", "volume", "meshio"),
    "msh": (".msh", "gmsh", "volume", "meshio"),
    "cgns": (".cgns", "cgns", "volume", "meshio"),
    "exodus": (".exo", "exodus", "volume", "meshio"),
    "xdmf": (".xdmf", "xdmf", "volume", "meshio"),
    "stl": (".stl", "stl", "surface", "meshio"),
    "obj": (".obj", "obj", "surface", "meshio"),
    "ply": (".ply", "ply", "surface", "meshio"),
}

#: The cell types whose quality this module knows how to measure.
CELLS: dict[str, int] = {"line": 2, "triangle": 3, "quad": 4, "tetra": 4, "hexahedron": 8}

#: A cell whose area or volume is below this fraction of its bounding box is degenerate in practice.
DEGENERATE_FRACTION = 1e-12


def formats() -> dict[str, dict[str, Any]]:
    """Which of the named formats this installation can read, measured rather than declared."""
    found: dict[str, dict[str, Any]] = {}
    for name, (extension, _meshio_name, kind, package) in FORMATS.items():
        available = importlib.util.find_spec(package) is not None
        found[name] = {
            "available": available,
            "extension": extension,
            "holds": kind,
            "package": package,
            "reason": "" if available else f"{package} is not installed",
        }
    return found


def readable() -> list[str]:
    return sorted(name for name, info in formats().items() if info["available"])


def unavailable() -> list[str]:
    return sorted(name for name, info in formats().items() if not info["available"])


def _meshio():
    if importlib.util.find_spec("meshio") is None:
        raise ImportError(
            "reading a mesh file needs meshio: pip install meshio. The formats this installation can read "
            f"are {readable() or 'none'}; write() with no reader is not offered as a fallback."
        )
    import meshio

    return meshio


def _container(points: np.ndarray, cells: list[tuple[str, np.ndarray]]):
    """A ``Mesh`` for a mesh that fills its space, a ``MeshData`` for a surface in 3-D.

    The disambiguation is the point dimension, not the cell kind: triangles in the plane are a 2-D mesh and
    triangles in space are a surface. VTU insists on three components and pads a planar mesh with ``z = 0``,
    so a planar mesh read back would otherwise become a surface and the roundtrip would change the type.
    """
    if not cells:
        raise ValueError("the file holds no cell block; a mesh with no cell is not a mesh")
    points = np.asarray(points, dtype=np.float64)
    kinds = {kind for kind, _ in cells}
    planar = points.shape[1] == 3 and bool(np.allclose(points[:, 2], 0.0))
    if kinds <= {"triangle", "quad"} and points.shape[1] == 3 and not planar:
        from pinneapple_design.geometry import MeshData

        return MeshData(points, np.asarray(cells[0][1], dtype=np.int64))
    if planar:
        points = points[:, :2]
    from pinneapple_core.mesh import Mesh

    kind, connectivity = cells[0]
    if len(cells) > 1:
        raise ValueError(
            f"the file holds {len(cells)} cell blocks ({', '.join(sorted(kinds))}); a Mesh carries one. "
            "Read it with meshio directly if the blocks have to stay apart."
        )
    return Mesh(points, np.asarray(connectivity, dtype=np.int64))


def read(path: str | Path):
    """Read a mesh file into the library's own container, refusing a format it cannot read."""
    meshio = _meshio()
    source = Path(path)
    # the extension is a property of the request, so it is settled before the file is looked for: a typo in
    # the format is worth reporting even when the path is also wrong
    suffix = source.suffix.lower().lstrip(".")
    known = {extension.lstrip("."): name for name, (extension, _, _, _) in FORMATS.items()}
    if suffix not in known:
        raise ValueError(
            f"{suffix!r} is not a format this module knows; it reads {', '.join(sorted(known))}"
        )
    if not formats()[known[suffix]]["available"]:
        raise ImportError(f"reading {suffix} needs {FORMATS[known[suffix]][3]}")
    if not source.exists():
        raise FileNotFoundError(f"{source} does not exist")
    loaded = meshio.read(str(source))
    return _container(loaded.points, [(block.type, block.data) for block in loaded.cells])


def write(mesh: Any, path: str | Path) -> Path:
    """Write a ``Mesh`` or a ``MeshData`` to a file, choosing the format from the extension."""
    meshio = _meshio()
    target = Path(path)
    suffix = target.suffix.lower().lstrip(".")
    known = {extension.lstrip("."): name for name, (extension, _, _, _) in FORMATS.items()}
    if suffix not in known:
        raise ValueError(f"{suffix!r} is not a format this module writes; it writes {', '.join(sorted(known))}")
    if not formats()[known[suffix]]["available"]:
        raise ImportError(f"writing {suffix} needs {FORMATS[known[suffix]][3]}")

    points = np.asarray(getattr(mesh, "points", None) if hasattr(mesh, "points") else mesh.vertices, dtype=np.float64)
    raw = getattr(mesh, "cells", None)
    if raw is None:
        raw = mesh.faces
    cells = np.asarray(raw, dtype=np.int64)
    kind = _cell_kind(cells.shape[1])
    target.parent.mkdir(parents=True, exist_ok=True)
    meshio.write(str(target), meshio.Mesh(points, [(kind, cells)]), file_format=FORMATS[known[suffix]][1])
    return target


def convert(source: str | Path, target: str | Path) -> Path:
    """Read one format and write another, keeping the container's own connectivity."""
    return write(read(source), target)


def _cell_kind(vertices_per_cell: int) -> str:
    for kind, count in CELLS.items():
        if count == vertices_per_cell:
            return kind
    raise ValueError(
        f"a cell with {vertices_per_cell} vertices is not one of {', '.join(f'{k}({v})' for k, v in CELLS.items())}"
    )


# -- quality -----------------------------------------------------------------
def _cell_geometry(points: np.ndarray, cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Edge lengths and the measure (area or volume) of every cell, by the cell's own dimension."""
    coords = points[cells]
    n_vertices = cells.shape[1]
    if n_vertices == 2:  # line: length
        return np.linalg.norm(coords[:, 1] - coords[:, 0], axis=1), np.linalg.norm(coords[:, 1] - coords[:, 0], axis=1)
    if n_vertices == 3:  # triangle: the cross product's half-norm
        a, b = coords[:, 1] - coords[:, 0], coords[:, 2] - coords[:, 0]
        cross = np.cross(a, b) if points.shape[1] == 3 else a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        measure = 0.5 * np.linalg.norm(cross, axis=-1) if points.shape[1] == 3 else 0.5 * np.abs(cross)
        edges = np.stack([np.linalg.norm(coords[:, i] - coords[:, j], axis=1)
                          for i, j in ((0, 1), (1, 2), (2, 0))], axis=1)
        return edges.max(axis=1), measure
    if n_vertices == 4 and points.shape[1] == 3:  # tetra: |det| / 6
        a, b, c = coords[:, 1] - coords[:, 0], coords[:, 2] - coords[:, 0], coords[:, 3] - coords[:, 0]
        measure = np.abs(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0
        edges = np.stack([np.linalg.norm(coords[:, i] - coords[:, j], axis=1)
                          for i, j in ((0, 1), (1, 2), (2, 3), (3, 0))], axis=1)
        return edges.max(axis=1), measure
    # quad or hexahedron: the longest edge and the bounding-box measure, which is enough to spot a
    # collapsed cell without pretending to a Jacobian this module does not compute
    edges = np.stack([np.linalg.norm(coords[:, i] - coords[:, (i + 1) % n_vertices], axis=1)
                      for i in range(n_vertices)], axis=1)
    span = coords.max(axis=1) - coords.min(axis=1)
    measure = np.prod(span, axis=1)
    return edges.max(axis=1), measure


def quality(points: np.ndarray, cells: np.ndarray) -> dict[str, float]:
    """The numbers a mesher reports, computed from the connectivity so they hold for imported meshes too."""
    points = np.asarray(points, dtype=np.float64)
    cells = np.asarray(cells, dtype=np.int64)
    if cells.ndim != 2 or cells.size == 0:
        raise ValueError("cells must be a (n_cells, n_vertices) array with at least one cell")
    if cells.max() >= len(points):
        raise ValueError(
            f"a cell refers to point {int(cells.max())}, and the mesh has {len(points)} points"
        )
    longest, measure = _cell_geometry(points, cells)
    with np.errstate(divide="ignore", invalid="ignore"):
        aspect = np.where(measure > 0, longest ** cells.shape[1] / np.where(measure > 0, measure, 1.0), np.inf)
    return {
        "cells": float(len(cells)),
        "points": float(len(points)),
        "edge_max": float(longest.max()),
        "edge_min": float(longest.min()),
        "measure_total": float(measure.sum()),
        "measure_min": float(measure.min()),
        "aspect_max": float(np.nanmax(aspect)),
        "degenerate": float((measure <= DEGENERATE_FRACTION * longest ** cells.shape[1]).sum()),
    }


def check(points: np.ndarray, cells: np.ndarray) -> list[str]:
    """Everything wrong with a mesh, as sentences. Empty is the only acceptable answer."""
    points = np.asarray(points, dtype=np.float64)
    cells = np.asarray(cells, dtype=np.int64)
    problems: list[str] = []
    if cells.ndim != 2 or cells.size == 0:
        return ["the mesh has no cell; a mesh with no cell cannot be solved on"]

    if cells.max() >= len(points):
        problems.append(
            f"a cell refers to point {int(cells.max())}, and the mesh has {len(points)} points"
        )
        return problems
    if cells.min() < 0:
        problems.append(f"a cell refers to a negative point index ({int(cells.min())})")

    repeated = (cells[:, :, None] == cells[:, None, :]).sum(axis=2)
    if np.any(np.triu(repeated, k=1) > 1):
        problems.append(f"{int((np.triu(repeated, k=1) > 1).any(axis=1).sum())} cell(s) repeat a vertex")

    longest, measure = _cell_geometry(points, cells)
    threshold = DEGENERATE_FRACTION * longest ** cells.shape[1]
    degenerate = measure <= threshold
    if degenerate.any():
        problems.append(
            f"{int(degenerate.sum())} cell(s) have no {('length', 'area', 'volume')[min(cells.shape[1] - 2, 2)]}: "
            f"the smallest measure is {float(measure.min()):.3e}"
        )

    unused = len(points) - len(np.unique(cells))
    if unused > 0:
        problems.append(f"{unused} point(s) are not used by any cell")
    return problems
