"""Out-of-process Gmsh adapter: a separately installed ``gmsh`` executable and standard files.

This module is the commercial-safe side of the Gmsh boundary described in
``docs/adr/ADR-0001-gmsh-license-boundary.md``. It never imports the ``gmsh`` Python package and never loads
``libgmsh`` into this process: it writes a ``.geo`` script, runs ``gmsh`` as a subprocess and reads the resulting
``.msh`` with :mod:`meshio`.

    from pinneapple_design.geometry.mesh.gmsh_cli import generate_mesh_cli
    out = generate_mesh_cli("cylinder", [0.5, 2.0], h=0.1, out_dir="mesh_out")
    out["n_elements"], out["backend"]        # tetrahedra, "gmsh-cli"

The executable is found on ``PATH`` or named by ``PINNEAPPLE_GMSH`` (the whole command line, so a container or a
remote shell can be used). ``PINNEAPPLE_GMSH_BACKEND=cli`` makes :func:`generate_mesh` route here instead of the
in-process bindings.

Supported today: the five primitives and STEP/IGES files with uniform element size ``h``. Refinement balls,
boundary layers, enclosures, STL surfaces and unit scaling are intentionally refused rather than silently producing
a different mesh; those need the in-process research path or a dedicated ``.geo`` script.
"""
from __future__ import annotations

import math
import os
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["BINARY", "COMMAND_ENV", "BACKEND_ENV", "build_geo", "find_command", "generate_mesh_cli"]

BINARY = "gmsh"
COMMAND_ENV = "PINNEAPPLE_GMSH"
BACKEND_ENV = "PINNEAPPLE_GMSH_BACKEND"
TIMEOUT_ENV = "PINNEAPPLE_GMSH_TIMEOUT"
DEFAULT_TIMEOUT = 600.0

PRIMITIVES = {"box": (3, 3), "cylinder": (3, 2), "sphere": (3, 1), "rectangle": (2, 2), "disk": (2, 1)}
DEFAULT_DIMENSIONS = {"box": [1.0, 1.0, 1.0], "cylinder": [0.5, 1.0], "sphere": [0.5], "rectangle": [1.0, 1.0],
                      "disk": [0.5]}
FILE_TYPES = (".step", ".stp", ".iges", ".igs")
_CELL_TYPES = {"triangle", "quad", "tetra", "hexahedron", "wedge", "pyramid"}
_EDGES = {
    "triangle": ((0, 1), (1, 2), (2, 0)),
    "quad": ((0, 1), (1, 2), (2, 3), (3, 0)),
    "tetra": ((0, 1), (1, 2), (2, 0), (3, 0), (3, 1), (3, 2)),
    "hexahedron": ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                   (0, 4), (1, 5), (2, 6), (3, 7)),
    "wedge": ((0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)),
    "pyramid": ((0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 4), (2, 4), (3, 4)),
}


def find_command() -> list[str]:
    """The command line for Gmsh, from ``PINNEAPPLE_GMSH`` or ``PATH``."""
    raw = os.environ.get(COMMAND_ENV, "").strip()
    if raw:
        return shlex.split(raw)
    found = shutil.which(BINARY)
    if not found:
        raise RuntimeError(f"out-of-process meshing needs a gmsh executable: install Gmsh and put it on PATH, "
                           f"or set {COMMAND_ENV} to the command line (for example "
                           f"'{COMMAND_ENV}=\"/opt/gmsh/bin/gmsh\"')")
    return [found]


def _quote(path: str | os.PathLike[str]) -> str:
    return '"' + str(path).replace("\\", "\\\\").replace('"', '\\"') + '"'


def _num(value: float) -> str:
    return repr(float(value))


def _primitive_lines(shape: str, d: list[float], o: list[float]) -> list[str]:
    x, y, z = o
    if shape == "box":
        return [f"Box({_num(x)}, {_num(y)}, {_num(z)}, {_num(d[0])}, {_num(d[1])}, {_num(d[2])});"]
    if shape == "cylinder":
        return [f"Cylinder({_num(x)}, {_num(y)}, {_num(z)}, 0, 0, {_num(d[1])}, {_num(d[0])});"]
    if shape == "sphere":
        return [f"Sphere({_num(x)}, {_num(y)}, {_num(z)}, {_num(d[0])});"]
    if shape == "rectangle":
        return [f"Rectangle({_num(x)}, {_num(y)}, {_num(z)}, {_num(d[0])}, {_num(d[1])});"]
    return [f"Disk({_num(x)}, {_num(y)}, {_num(z)}, {_num(d[0])}, {_num(d[0])});"]


def build_geo(geometry: str = "box", dimensions: list[float] | None = None, h: float = 0.25,
              dim: int | None = None, origin: list[float] | None = None, scale: float = 1.0) -> str:
    """A ``.geo`` script that meshes one primitive or one STEP/IGES file at uniform size ``h``."""
    if not (isinstance(h, (int, float)) and math.isfinite(h) and h > 0):
        raise ValueError("h must be a positive length in metres")
    if scale != 1.0:
        raise ValueError("the out-of-process adapter does not scale imported geometry: convert the file to metres "
                         "first, or use the in-process research path")
    shape = str(geometry).strip()
    ext = Path(shape).suffix.lower()
    o = [float(x) for x in (origin or [])] + [0.0] * (3 - len(origin or []))
    if len(o) != 3 or not all(math.isfinite(x) for x in o):
        raise ValueError("origin needs up to 3 finite coordinates (metres)")
    lines = ['SetFactory("OpenCASCADE");', f"Mesh.MeshSizeMin = {_num(h)};", f"Mesh.MeshSizeMax = {_num(h)};",
             "Mesh.Algorithm = 6;", "Mesh.Algorithm3D = 1;", "Mesh.MshFileVersion = 2.2;"]
    if shape in PRIMITIVES:
        d = [float(v) for v in (dimensions or DEFAULT_DIMENSIONS[shape])]
        if len(d) != PRIMITIVES[shape][1] or min(d) <= 0:
            raise ValueError(f"{shape} needs {PRIMITIVES[shape][1]} positive dimensions (metres), got {d}")
        lines += _primitive_lines(shape, d, o)
        target = PRIMITIVES[shape][0]
    elif ext in FILE_TYPES:
        if "://" in shape:
            raise ValueError("geometry must be a local file path; URLs are not fetched")
        if not os.path.isfile(shape):
            raise ValueError(f"no such file: {shape}")
        lines.append(f"Merge {_quote(Path(shape).resolve())};")
        target = 3
    elif ext == ".stl":
        raise ValueError("the out-of-process adapter does not classify STL surfaces into a volume; use a STEP/IGES "
                         "file, a primitive, or the in-process research path")
    else:
        raise ValueError(f"geometry must be one of {sorted(PRIMITIVES)} or a {'/'.join(FILE_TYPES)} file")
    if dim is not None and int(dim) not in (2, 3):
        raise ValueError("dim must be 2 or 3")
    lines.append(f"Mesh {int(dim or target)};")
    lines.append('Save "mesh.msh";')
    return "\n".join(lines) + "\n"


def _edge_lengths(points: np.ndarray, cells: np.ndarray, kind: str) -> np.ndarray:
    edges = np.asarray(_EDGES[kind], int)
    a = points[cells[:, edges[:, 0]]]
    b = points[cells[:, edges[:, 1]]]
    return np.linalg.norm(a - b, axis=2)


def _measures(points: np.ndarray, cells: np.ndarray, kind: str) -> np.ndarray:
    if kind == "triangle":
        a, b, c = points[cells[:, 0]], points[cells[:, 1]], points[cells[:, 2]]
        return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if kind == "quad":
        a, b, c, d = (points[cells[:, k]] for k in range(4))
        return 0.5 * (np.linalg.norm(np.cross(b - a, c - a), axis=1)
                      + np.linalg.norm(np.cross(c - a, d - a), axis=1))
    if kind == "tetra":
        a, b, c, d = (points[cells[:, k]] for k in range(4))
        return np.abs(np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a)) / 6.0
    # hexahedron, wedge and pyramid: split into tetrahedra from vertex 0
    splits = {"hexahedron": ((1, 2, 5), (1, 5, 6), (1, 6, 4), (4, 6, 7), (1, 4, 7), (1, 7, 5)),
              "wedge": ((1, 2, 4), (2, 5, 4), (2, 3, 5), (3, 4, 5)),
              "pyramid": ((1, 2, 4), (2, 3, 4))}
    a = points[cells[:, 0]]
    total = np.zeros(len(cells), float)
    for i, j, k in splits[kind]:
        total += np.abs(np.einsum("ij,ij->i", np.cross(points[cells[:, i]] - a, points[cells[:, j]] - a),
                                  points[cells[:, k]] - a)) / 6.0
    return total


def _summary(msh_path: Path, out_dir: Path) -> dict[str, Any]:
    try:
        import meshio
    except ImportError:
        raise RuntimeError("the out-of-process adapter reads the .msh with meshio: pip install meshio") from None
    m = meshio.read(msh_path)
    points = np.asarray(m.points, float)
    blocks = [(b.type, np.asarray(b.data, int)) for b in m.cells if b.type in _CELL_TYPES and len(b.data)]
    dim = 3 if any(k in {"tetra", "hexahedron", "wedge", "pyramid"} for k, _ in blocks) else 2
    blocks = [(k, c) for k, c in blocks if (3 if k in {"tetra", "hexahedron", "wedge", "pyramid"} else 2) == dim]
    if not blocks:
        raise RuntimeError(f"gmsh produced no {dim}-D elements in {msh_path}")
    all_edges, ratios, measures = [], [], []
    for kind, cells in blocks:
        e = _edge_lengths(points, cells, kind)
        all_edges.append(e.ravel())
        ratios.append(e.max(axis=1) / np.maximum(e.min(axis=1), 1e-300))
        measures.append(_measures(points, cells, kind))
    edges = np.concatenate(all_edges) if all_edges else np.zeros(0)
    ratio = np.concatenate(ratios) if ratios else np.zeros(0)
    measure = float(np.concatenate(measures).sum()) if measures else 0.0
    files = {"msh": str(msh_path)}
    vtu = out_dir / "mesh.vtu"
    try:
        meshio.write(vtu, m)
        files["vtu"] = str(vtu)
    except Exception:  # noqa: BLE001 - the .msh is the contract; the VTU is a convenience
        pass
    return {"dim": int(dim), "n_nodes": int(len(points)), "n_elements": int(sum(len(c) for _, c in blocks)),
            "element_counts": {k: int(len(c)) for k, c in blocks},
            "sicn_min": None, "sicn_mean": None, "gamma_min": None, "gamma_mean": None,
            "aspect_ratio_max": float(ratio.max()) if len(ratio) else math.nan,
            "aspect_ratio_mean": float(ratio.mean()) if len(ratio) else math.nan,
            "volume": measure if dim == 3 else None, "area": measure if dim == 2 else None,
            "h_min": float(edges.min()) if len(edges) else math.nan,
            "h_mean": float(edges.mean()) if len(edges) else math.nan,
            "h_max": float(edges.max()) if len(edges) else math.nan,
            "files": files, "backend": "gmsh-cli"}


def generate_mesh_cli(geometry: str = "box", dimensions: list[float] | None = None, h: float = 0.25,
                      out_dir: str | None = None, dim: int | None = None, origin: list[float] | None = None,
                      scale: float = 1.0, timeout: float | None = None) -> dict[str, Any]:
    """Mesh through a separate ``gmsh`` process and rate the elements that come back.

    The summary has the shape of :func:`~.generate.generate_mesh`, with ``sicn`` and ``gamma`` left as ``None``:
    those are Gmsh API quantities, and asking for them here would mean loading the library in-process. The aspect
    ratio, the element counts, the measures and the edge lengths are computed from the ``.msh`` itself.
    """
    if scale != 1.0:
        raise ValueError("the out-of-process adapter does not scale imported geometry: convert the file to metres "
                         "first, or use the in-process research path")
    target = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="pinneapple-gmsh-"))
    target.mkdir(parents=True, exist_ok=True)
    geo = target / "mesh.geo"
    geo.write_text(build_geo(geometry, dimensions, h, dim, origin, scale), encoding="utf-8")
    command = [*find_command(), "-v", "2", str(geo)]
    limit = float(timeout if timeout is not None else os.environ.get(TIMEOUT_ENV, DEFAULT_TIMEOUT))
    result = subprocess.run(command, cwd=target, capture_output=True, text=True, timeout=limit)
    msh = target / "mesh.msh"
    if result.returncode != 0 or not msh.is_file():
        tail = (result.stderr or result.stdout or "").strip().splitlines()[-5:]
        detail = f": {' | '.join(tail)}" if tail else ""
        raise RuntimeError(f"gmsh failed (exit {result.returncode}) and produced no {msh.name}{detail}")
    return _summary(msh, target)
