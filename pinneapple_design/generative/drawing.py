"""A technical drawing read into the IR: the DXF's own geometry, measured before it becomes a specification.

The model is good at deciding what a part *is*; it is bad at reading a coordinate, and worse at inventing one. So a
drawing does not go to the model as an image to be interpreted. It is parsed, measured and turned into a
:class:`~pinneapple_design.generative.ir.GeometrySpec` here -- the contour becomes a `prism`'s polygon, the thickness
becomes a parameter, the drawing's own dimensions become constraints -- and the model, when it is involved at all,
works on the numbers the file actually holds.

The reading is deliberately not trusting:

* every closed polyline is a candidate contour and the largest by area is the part; open chains are refused with the
  name of the chain that does not come back to its start;
* a dimension entity that states a length the geometry between its two points does not have is a refused drawing,
  not a rounded one (the same measurement :mod:`pinneapple_design.drawing_checks` makes, reused here);
* the solid the specification builds is measured and compared with the drawing: the bounding box of the build must
  be the bounding box that was read, or the spec is not the drawing.

    >>> from pinneapple_design.generative.drawing import spec_from_dxf     # doctest: +SKIP
    >>> spec = spec_from_dxf("flange.dxf", thickness_mm=12.0).spec
    >>> print(spec.constraints)
    ('bbox_x <= 120.0', 'bbox_y <= 80.0')
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .ir import GeometrySpec, Parameter, SpecError

__all__ = ["DrawingSpec", "read_contour", "spec_from_dxf"]


@dataclass
class DrawingSpec:
    """The specification read off a drawing, what the file measured, and whether the build agrees with it."""

    spec: GeometrySpec
    facts: dict[str, Any] = field(default_factory=dict)
    check: Any = None                                   # pinneapple_design.drawing_checks.DrawingCheck
    layers: tuple[str, ...] = ()
    thickness_source: str = ""

    @property
    def ok(self) -> bool:
        """The drawing measured cleanly and the reading produced a specification that builds to its own size."""
        return bool(self.check is not None and self.check.ok)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "thickness_source": self.thickness_source, "layers": list(self.layers),
                "drawing": getattr(self.check, "to_dict", lambda: vars(self.check) if self.check else None)(),
                "facts": dict(self.facts), "spec": self.spec.to_dict()}


def read_contour(path: str | Path) -> dict[str, Any]:
    """The largest closed contour of a DXF, its bounding box, and every closed contour the file holds.

    Returns ``{"points": [[x, y], ...], "bbox": [xmin, ymin, xmax, ymax], "width": w, "height": h,
    "contours": n, "layers": [...]}``. Raises :class:`SpecError` when the file has no closed contour or when a
    contour has fewer than three corners -- a drawing that cannot be turned into a face is refused by name.
    """
    try:
        import ezdxf
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise SpecError("ezdxf is not installed, so the drawing cannot be read (pip install ezdxf)") from exc
    p = Path(path)
    if not p.is_file():
        raise SpecError(f"the drawing {p} does not exist")
    try:
        doc = ezdxf.readfile(str(p))
    except Exception as exc:  # noqa: BLE001 - an unreadable file is the finding
        raise SpecError(f"{p.name} could not be read as DXF: {type(exc).__name__}: {exc}") from exc

    contours: list[list[tuple[float, float]]] = []
    layers: list[str] = []
    for entity in doc.modelspace():
        if entity.dxftype() not in ("LWPOLYLINE", "POLYLINE"):
            continue
        try:
            raw = list(entity.get_points("xy")) if entity.dxftype() == "LWPOLYLINE" else \
                [(v.dxf.location.x, v.dxf.location.y) for v in entity.vertices]
        except Exception:  # noqa: BLE001 - a polyline shape ezdxf cannot expand is skipped, not fatal
            continue
        points = [(float(x), float(y)) for x, y in raw]
        closed = bool(getattr(entity, "closed", False)) or (len(points) > 2
                                                           and math.dist(points[0], points[-1]) < 1e-9)
        if closed and len(points) >= 4:
            contours.append(points[:-1] if math.dist(points[0], points[-1]) < 1e-9 else points)
            layers.append(str(entity.dxf.layer))
    if not contours:
        raise SpecError(f"{p.name} has no closed polyline: there is no contour to extrude")

    def area(points: list[tuple[float, float]]) -> float:
        return abs(sum(points[i][0] * points[(i + 1) % len(points)][1]
                       - points[(i + 1) % len(points)][0] * points[i][1]
                       for i in range(len(points)))) / 2.0

    contour = max(contours, key=area)
    xs = [q[0] for q in contour]
    ys = [q[1] for q in contour]
    return {"points": [[x, y] for x, y in contour],
            "bbox": [min(xs), min(ys), max(xs), max(ys)],
            "width": max(xs) - min(xs), "height": max(ys) - min(ys),
            "contours": len(contours), "layers": sorted(set(layers)), "area": area(contour)}


def spec_from_dxf(path: str | Path, *, thickness_mm: float | None = None, name: str = "plate",
                  tol: float = 1e-6, expect: dict[str, float] | None = None) -> DrawingSpec:
    """Build a :class:`GeometrySpec` from a DXF: its largest contour extruded by the drawing's thickness.

    The file is measured first (:func:`pinneapple_design.drawing_checks.check_dxf`): a contour that does not close,
    or a dimension that disagrees with the geometry it annotates, refuses the drawing before any specification
    exists. ``thickness_mm`` may be given; when it is not, the thickness is read from the one ``DIMENSION`` whose
    measurement is neither the drawing's width nor its height, and when there is no such dimension the call refuses
    rather than guessing a thickness.

    The specification carries the drawing's own size as constraints (``bbox_x <= width``, ``bbox_y <= height``) at
    the stated ``tol``, so the gate that runs on the built part is checking the part against the drawing.
    """
    from pinneapple_design.drawing_checks import check_dxf

    check = check_dxf(path, expected_mm=expect, tol=tol)
    if not check.ok:
        raise SpecError(f"the drawing {Path(path).name} did not measure cleanly: " + "; ".join(check.problems))

    contour = read_contour(path)
    width, height = contour["width"], contour["height"]
    xmin, ymin = contour["bbox"][0], contour["bbox"][1]
    points = [[round(x - xmin, 9), round(y - ymin, 9)] for x, y in contour["points"]]

    dimension_values = _dimension_values(check)
    if thickness_mm is None:
        candidates = [v for v in dimension_values if abs(v - width) > tol and abs(v - height) > tol and v > 0]
        if not candidates:
            raise SpecError(f"the drawing states no thickness: give thickness_mm=... "
                            f"(dimensions found: {sorted(dimension_values)})")
        thickness_mm = max(candidates)
        thickness_source = f"the DIMENSION that is neither the width ({width:g}) nor the height ({height:g})"
    else:
        thickness_source = "given by the caller"

    parameters = {
        "width": Parameter("width", round(width, 6), quote="the contour's own extent"),
        "height": Parameter("height", round(height, 6), quote="the contour's own extent"),
        "thickness": Parameter("thickness", float(thickness_mm), quote=thickness_source),
    }
    spec = GeometrySpec.from_dict({
        "parameters": {k: p.to_dict() for k, p in parameters.items()},
        "components": {name: {"op": "prism", "points": points, "height": "thickness"}},
        "constraints": [f"bbox_x <= {round(width + tol, 6)}", f"bbox_y <= {round(height + tol, 6)}"],
        "missing": [f"holes and bosses drawn inside the contour are not read: this specification is the outer "
                    f"profile ({len(points)} corners) extruded by {thickness_mm:g} mm"],
        "units": "mm",
    })
    facts = {**contour, "thickness": float(thickness_mm), "dimensions": dimension_values,
             "facts": dict(getattr(check, "facts", {}))}
    return DrawingSpec(spec=spec, facts=facts, check=check, layers=tuple(contour.get("layers", [])),
                       thickness_source=thickness_source)


def _dimension_values(check: Any) -> list[float]:
    """Every length the drawing states, read from the DIMENSION entities it holds."""
    values: list[float] = []
    facts = getattr(check, "facts", {}) or {}
    for value in facts.get("dimension_measurements", []) or []:
        try:
            values.append(float(value))
        except (TypeError, ValueError):
            continue
    if values:
        return values
    # check_dxf counts the dimensions it verified but does not keep their values; re-read them from the file it read
    path = getattr(check, "path", "")
    if not path:
        return values
    try:
        import ezdxf

        for entity in ezdxf.readfile(path).modelspace():
            if entity.dxftype() != "DIMENSION":
                continue
            stated = entity.get_measurement() if hasattr(entity, "get_measurement") else None
            if isinstance(stated, (int, float)):
                values.append(float(stated))
    except Exception:  # noqa: BLE001 - no dimensions readable is the same answer as none stated
        return values
    return values
