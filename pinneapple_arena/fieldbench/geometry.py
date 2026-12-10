"""2-D geometry from a DXF file: the outline as polylines, a fixed-length shape descriptor, and boundary points.

A DXF describes a shape, not a field. What a field surrogate needs is points with values on them, so this module is
not a reader of cases — it is the piece that turns a *parametric family of outlines* into numbers a model can read:

* :func:`read_outline` — the entities of a 2-D DXF as polylines, with the ones it cannot read named in
  ``Outline.ignored`` instead of dropped;
* :func:`shape_descriptor` — a fixed, ordered set of shape numbers (size, perimeter, area, compactness, aspect,
  moments around the centroid). These go into the design vector of a case, which is how a corpus of DXF geometries
  becomes a parametric study without remeshing anything;
* :func:`boundary_points` — the outline resampled to a given number of points, for the case where the data itself
  lives on the boundary (a wall, a profile, a blade surface).

The reader is small and dependency-free: 2-D ``LINE``, ``LWPOLYLINE``, ``POLYLINE``, ``CIRCLE`` and ``ARC`` — what a
CAD package exports for a 2-D profile — and it *reports* every entity it did not read (``SPLINE``, ``INSERT``, 3-D
faces) rather than producing a shape with a piece missing. A block's definition is read where the file writes it; the
``INSERT`` that places it is counted as ignored, so a file that draws everything through blocks says so instead of
looking complete. Use ezdxf where the whole format is needed; use this where the outline is what matters and it has to
be said exactly what was read.

    >>> outline = read_outline("volutes/volute_a.dxf")            # doctest: +SKIP
    >>> outline.n_polylines, outline.ignored                      # doctest: +SKIP
    (2, {'SPLINE': 1})
    >>> round(shape_descriptor(outline)["compactness"], 3)         # doctest: +SKIP
    0.63
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["Outline", "UnsupportedDxf", "read_outline", "shape_descriptor", "boundary_points", "DESCRIPTOR_NAMES",
           "SUPPORTED_ENTITIES", "DRAWS_GEOMETRY"]

#: A ``CIRCLE``/``ARC`` becomes this many segments over a full turn before anything else happens to it.
_ARC_SEGMENTS = 64

#: The entities this reader understands. Everything else lands in ``Outline.ignored``.
SUPPORTED_ENTITIES = ("LINE", "LWPOLYLINE", "POLYLINE", "CIRCLE", "ARC")

#: Tokens that structure the file rather than draw anything: they are not entities and are never reported as ignored.
_STRUCTURAL = frozenset({"SECTION", "ENDSEC", "EOF", "TABLE", "ENDTAB", "BLOCK", "ENDBLK", "CLASSES", "HEADER",
                         "OBJECTS", "THUMBNAILIMAGE", "VPORT", "LAYER", "LTYPE", "STYLE", "VIEW", "UCS", "APPID",
                         "DIMSTYLE", "BLOCK_RECORD"})

#: Entities an unread one of which means the outline is incomplete — as opposed to annotations (``TEXT``,
#: ``DIMENSION``, ``HATCH``), which draw on the drawing but not the shape. A file is refused for the first set only.
DRAWS_GEOMETRY = frozenset({"SPLINE", "INSERT", "ELLIPSE", "3DFACE", "SOLID", "TRACE", "REGION", "BODY", "MESH",
                            "POLYFACE", "SURFACE", "HELIX"})

#: The descriptor's fields, in the order :func:`shape_descriptor` returns them. Fixed, because the column order of a
#: design vector built from it has to mean the same thing in every run.
DESCRIPTOR_NAMES = ("n_polylines", "n_vertices", "closed_share", "bbox_width", "bbox_height", "bbox_diagonal",
                    "perimeter", "area", "area_fraction", "compactness", "aspect", "centroid_x", "centroid_y",
                    "gyration_radius", "vertices_per_perimeter")


class UnsupportedDxf(ValueError):
    """The file is not a 2-D ASCII DXF this reader can open, or it holds no 2-D outline at all."""


@dataclass(frozen=True)
class Outline:
    """The polylines of one DXF, and what was left out."""

    polylines: tuple[np.ndarray, ...]
    ignored: dict[str, int] = field(default_factory=dict)
    source: str = ""

    @property
    def n_polylines(self) -> int:
        return len(self.polylines)

    @property
    def n_vertices(self) -> int:
        return int(sum(len(p) for p in self.polylines))


def read_outline(path: str | Path) -> Outline:
    """Read a 2-D DXF into polylines; unreadable entities are counted in ``Outline.ignored``, never dropped."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    polylines: list[np.ndarray] = []
    ignored: dict[str, int] = {}
    for kind, codes, vertices in _entities(path):
        if kind == "LINE":
            polylines.append(np.array([[_first(codes, 10), _first(codes, 20)],
                                       [_first(codes, 11), _first(codes, 21)]], np.float64))
        elif kind == "LWPOLYLINE":
            _keep(polylines, _zip(_all(codes, 10), _all(codes, 20)), kind, ignored)
        elif kind == "POLYLINE":
            _keep(polylines, _zip([v[0] for v in vertices], [v[1] for v in vertices]), kind, ignored)
        elif kind in ("CIRCLE", "ARC"):
            arc = _arc(codes)
            if arc is None:
                ignored[kind] = ignored.get(kind, 0) + 1
            else:
                polylines.append(arc)
        elif kind:
            ignored[kind] = ignored.get(kind, 0) + 1
    if not polylines:
        raise UnsupportedDxf(f"{path.name}: no 2-D outline found ({', '.join(sorted(ignored)) or 'no entities'}); "
                             f"this reader understands {', '.join(SUPPORTED_ENTITIES)}")
    return Outline(tuple(polylines), ignored, str(path))


def _keep(into: list[np.ndarray], points: np.ndarray, kind: str, ignored: dict[str, int]) -> None:
    if len(points) >= 2:
        into.append(points)
    else:
        ignored[kind] = ignored.get(kind, 0) + 1


def shape_descriptor(outline: Outline) -> dict[str, float]:
    """The ordered shape numbers of an outline: size, slenderness, compactness, and where the mass sits.

    Size and position are kept rather than normalised away — ``bbox_width`` and ``perimeter`` say how big the shape
    is in the file's own units, ``centroid_x`` where it is. ``compactness``, ``aspect`` and ``area_fraction`` describe
    it independently of size, which is the part that carries a parametric family."""
    points = np.concatenate(list(outline.polylines), axis=0)
    low, high = points.min(axis=0), points.max(axis=0)
    width, height = float(high[0] - low[0]), float(high[1] - low[1])
    bbox_area = width * height
    closed = [bool(np.allclose(p[0], p[-1])) for p in outline.polylines]
    perimeter = float(sum(_length(p, closed=c) for p, c in zip(outline.polylines, closed, strict=True)))
    area = float(sum(abs(_signed_area(p)) for p in outline.polylines if len(p) >= 3))
    centre = points.mean(axis=0)
    gyration = float(np.sqrt(np.mean(np.sum((points - centre) ** 2, axis=1))))
    return {
        "n_polylines": float(outline.n_polylines),
        "n_vertices": float(outline.n_vertices),
        "closed_share": float(np.mean(closed)),
        "bbox_width": width,
        "bbox_height": height,
        "bbox_diagonal": float(math.hypot(width, height)),
        "perimeter": perimeter,
        "area": area,
        "area_fraction": area / bbox_area if bbox_area > 0 else 0.0,
        "compactness": (4.0 * math.pi * area / perimeter ** 2) if perimeter > 0 else 0.0,
        "aspect": (width / height) if height > 0 else 0.0,
        "centroid_x": float(centre[0]),
        "centroid_y": float(centre[1]),
        "gyration_radius": gyration,
        "vertices_per_perimeter": (outline.n_vertices / perimeter) if perimeter > 0 else 0.0,
    }


def boundary_points(outline: Outline, n: int, *, scale: str = "chord") -> np.ndarray:
    """``n`` points spread by arc length over the outline, in a frame the shape cannot drift out of.

    ``scale="chord"`` shifts the bounding box to the origin and divides by its longest side — what a surrogate wants,
    because a design's translation and overall size stop being channels it has to learn. ``scale="raw"`` keeps the
    file's coordinates."""
    if n < 3:
        raise ValueError("n must be at least 3")
    if scale not in ("chord", "raw"):
        raise ValueError("scale must be 'chord' or 'raw'")
    curves = [_densify(p, closed=bool(np.allclose(p[0], p[-1]))) for p in outline.polylines]
    lengths = np.array([_length(c) for c in curves])
    total = float(lengths.sum())
    if total <= 0:
        raise ValueError("the outline has zero length")
    cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
    out = []
    for distance in np.linspace(0.0, total, int(n), endpoint=False):
        k = int(np.clip(np.searchsorted(cumulative, distance, side="right") - 1, 0, len(curves) - 1))
        out.append(_point_at(curves[k], float(distance - cumulative[k])))
    points = np.asarray(out, np.float64)
    if scale == "chord":
        low = points.min(axis=0)
        extent = float(np.max(points.max(axis=0) - low))
        points = (points - low) / (extent if extent > 0 else 1.0)
    return points


# ---------------------------------------------------------------------------------------------
# a small ASCII DXF reader
# ---------------------------------------------------------------------------------------------


def _entities(path: Path) -> list[tuple[str, list[tuple[int, float]], list[tuple[float, float]]]]:
    """Every entity as ``(type, codes, vertices)``.

    One pass over the file's ``(group code, value)`` pairs. Repeated codes are kept in order, because that is how a
    polyline stores its points (one ``10``/``20`` pair per vertex). The older ``POLYLINE`` format keeps its points in
    separate ``VERTEX`` entities, which are folded into the polyline that owns them."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:                                    # pragma: no cover - unreadable file
        raise UnsupportedDxf(f"{path.name}: cannot be read ({exc})") from exc
    lines = text.splitlines()
    if len(lines) < 4:
        raise UnsupportedDxf(f"{path.name}: too short to be a DXF")
    pairs: list[tuple[int, str]] = []
    for i in range(0, len(lines) - 1, 2):
        try:
            code = int(lines[i].strip())
        except ValueError:
            raise UnsupportedDxf(f"{path.name}: group code {lines[i]!r} is not a number at line {i + 1}") from None
        pairs.append((code, lines[i + 1].strip()))

    entities: list[tuple[str, list[tuple[int, float]], list[tuple[float, float]]]] = []
    kind = ""
    codes: list[tuple[int, float]] = []
    vertices: list[tuple[float, float]] = []
    for code, raw in pairs + [(0, "")]:                       # the sentinel flushes the last entity
        if code == 0:
            if kind == "VERTEX":
                if entities and entities[-1][0] == "POLYLINE":
                    entities[-1][2].append((_first(codes, 10), _first(codes, 20)))
            elif kind:
                entities.append((kind, codes, vertices))
            kind = raw
            codes, vertices = [], []
            continue
        codes.append((code, _number(raw)))
    return [e for e in entities if e[0] and e[0] not in _STRUCTURAL]


def _all(codes: list[tuple[int, float]], code: int) -> list[float]:
    """Every value of one group code, in file order."""
    return [value for c, value in codes if c == code]


def _first(codes: list[tuple[int, float]], code: int, default: float = 0.0) -> float:
    for c, value in codes:
        if c == code:
            return value
    return default


def _zip(xs: list[float], ys: list[float]) -> np.ndarray:
    n = min(len(xs), len(ys))
    return np.array([[xs[i], ys[i]] for i in range(n)], np.float64) if n else np.zeros((0, 2), np.float64)


def _number(raw: str) -> float:
    try:
        return float(raw)
    except ValueError:
        return 0.0


def _arc(codes: list[tuple[int, float]]) -> np.ndarray | None:
    cx, cy, radius = _first(codes, 10), _first(codes, 20), _first(codes, 40)
    if radius <= 0:
        return None
    start = _first(codes, 50, 0.0)
    end = _first(codes, 51, 360.0)
    sweep = (end - start) % 360.0 or 360.0
    angles = np.deg2rad(np.linspace(start, start + sweep, _ARC_SEGMENTS + 1))
    return np.stack([cx + radius * np.cos(angles), cy + radius * np.sin(angles)], axis=-1)


def _length(points: np.ndarray, *, closed: bool = False) -> float:
    if len(points) < 2:
        return 0.0
    deltas = np.diff(points, axis=0)
    total = float(np.sum(np.hypot(deltas[:, 0], deltas[:, 1])))
    if closed:
        total += float(np.hypot(*(points[-1] - points[0])))
    return total


def _signed_area(points: np.ndarray) -> float:
    x, y = points[:, 0], points[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _densify(points: np.ndarray, *, closed: bool) -> np.ndarray:
    if closed and not np.allclose(points[0], points[-1]):
        return np.vstack([points, points[:1]])
    return points


def _point_at(points: np.ndarray, distance: float) -> np.ndarray:
    if distance <= 0 or len(points) < 2:
        return points[0]
    deltas = np.diff(points, axis=0)
    lengths = np.hypot(deltas[:, 0], deltas[:, 1])
    cumulative = np.cumsum(lengths)
    if cumulative[-1] <= 0:
        return points[0]
    k = int(np.clip(np.searchsorted(cumulative, distance, side="right"), 0, len(cumulative) - 1))
    before = cumulative[k] - lengths[k]
    t = (distance - before) / lengths[k] if lengths[k] > 0 else 0.0
    return points[k] + t * deltas[k]
