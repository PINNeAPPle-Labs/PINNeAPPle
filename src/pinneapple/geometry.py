"""``pp.geometry``: a shape with named boundary parts, and the primitives to build one.

``Geometry`` is a :class:`pp.domain.Domain` whose boundary is cut into named pieces, which is what
a boundary condition needs: "u = 0 on the wall" is a statement about a *tag*, not about a set of
coordinates. It is the object ``pinneapple_core`` already defines; this module is the door.

The primitives are the CSG and SDF shapes ``pinneapple_design`` already ships — ``CSGRectangle``,
``CSGCircle``, unions, intersections, differences — so a geometry can be built without leaving the
public API. ``generate_mesh`` is here under its own namespace (:mod:`pinneapple.mesh`) because
meshing is a different act with a different failure mode.

    import pinneapple as pp

    plate = pp.geometry.CSGRectangle(0, 1, 0, 1)
    hole = pp.geometry.CSGCircle(0.5, 0.5, 0.1)
    shape = pp.geometry.CSGDifference(plate, hole)

    geometry = pp.geometry.Geometry(pp.domain.Domain([0, 0], [1, 1]),
                                    boundaries={"wall": lambda P: P[:, 0] < 1e-9,
                                                "outlet": lambda P: P[:, 0] > 1 - 1e-9})

Only geometry is bound here. A file format reader (STEP, DXF, STL) is bound as it is verified —
claiming one before it round-trips is how a library ends up with an importer nobody can trust.
The current state per format is in ``docs/program/status.json`` (phase 03).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # the names are resolved lazily below; this is what they are
    from pinneapple_core.geometry import Geometry
    from pinneapple_design.drawing_checks import DrawingCheck, check_dxf, check_step, step_roundtrip
    from pinneapple_design.geometry import (
        CSGCircle,
        CSGDifference,
        CSGEllipse,
        CSGIntersection,
        CSGPolygon,
        CSGRectangle,
        CSGUnion,
    )

__all__ = [
    "Geometry",
    "CSGRectangle",
    "CSGCircle",
    "CSGEllipse",
    "CSGPolygon",
    "CSGUnion",
    "CSGIntersection",
    "CSGDifference",
    "DrawingCheck",
    "check_dxf",
    "check_step",
    "step_roundtrip",
]

_EXPORTS = {
    # the meshed shape: a domain whose boundary parts are named
    "Geometry": ("pinneapple_core.geometry", "Geometry"),
    # the analytic primitives, already used by the presets and the design layer
    "CSGRectangle": ("pinneapple_design.geometry", "CSGRectangle"),
    "CSGCircle": ("pinneapple_design.geometry", "CSGCircle"),
    "CSGEllipse": ("pinneapple_design.geometry", "CSGEllipse"),
    "CSGPolygon": ("pinneapple_design.geometry", "CSGPolygon"),
    "CSGUnion": ("pinneapple_design.geometry", "CSGUnion"),
    "CSGIntersection": ("pinneapple_design.geometry", "CSGIntersection"),
    "CSGDifference": ("pinneapple_design.geometry", "CSGDifference"),
    # a drawing read back and measured, independently of the code that wrote it
    "DrawingCheck": ("pinneapple_design.drawing_checks", "DrawingCheck"),
    "check_dxf": ("pinneapple_design.drawing_checks", "check_dxf"),
    "check_step": ("pinneapple_design.drawing_checks", "check_step"),
    "step_roundtrip": ("pinneapple_design.drawing_checks", "step_roundtrip"),
}


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr = _EXPORTS[name]
        value = getattr(importlib.import_module(module_name), attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'pinneapple.geometry' has no attribute '{name}'")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
