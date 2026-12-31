"""The executor: a validated specification in, a real B-rep solid out, measured.

Nothing here asks a model anything. Every operation in :mod:`pinneapple_design.generative.ir` maps to one CadQuery /
OpenCASCADE call, the solid that comes back is measured (volume, bounding box, solids, validity), and the
measurements are what the :mod:`.gate` checks constraints against. A part is one solid unless the specification
says otherwise (a pattern of disjoint baffles is several solids in one component, which is legitimate); a component
that fails to build raises :class:`BuildError` with the operation path, which is what the repair prompt reads.

Placement convention, stated once so the prompt and the kernel agree: ``box`` and ``sphere`` are centred on the
origin; ``cylinder``, ``tube``, ``cone`` and ``prism`` stand on ``z = 0`` and rise along ``+z``; ``rotate`` and
``circular_pattern`` turn about an axis through the origin.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .ir import GeometrySpec

__all__ = ["BuildError", "BuiltComponent", "Build", "compile_spec", "export_build"]


class BuildError(RuntimeError):
    """The kernel refused the specification: the operation path, what it was asked to do, and what the kernel said."""


@dataclass
class BuiltComponent:
    """One component as built: its shape and its own measurements."""

    name: str
    shape: Any                                   # cadquery.Shape
    volume: float
    area: float
    bbox: tuple[float, float, float]             # x, y, z extents
    n_solids: int
    valid: bool
    closed: bool

    def to_dict(self) -> dict[str, Any]:
        return {"volume": self.volume, "area": self.area,
                "bbox": list(self.bbox), "n_solids": self.n_solids, "valid": self.valid, "closed": self.closed}


@dataclass
class Build:
    """Every component built, the flat measurements a constraint is evaluated over, and the overlapping pairs."""

    components: dict[str, BuiltComponent] = field(default_factory=dict)
    measurements: dict[str, float] = field(default_factory=dict)
    interferences: list[tuple[str, str, float]] = field(default_factory=list)

    def assembly(self) -> Any:
        """All components as one cadquery compound."""
        cq = _cadquery()
        return cq.Compound.makeCompound([c.shape for c in self.components.values()])

    @property
    def volume(self) -> float:
        return self.measurements.get("volume", 0.0)


def _cadquery():
    try:
        import cadquery as cq
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError('the generative CAD kernel needs cadquery: pip install "pinneapple[cad]"') from exc
    return cq


def compile_spec(spec: GeometrySpec, *, parameters: Mapping[str, float] | None = None,
                 interference_tolerance: float = 1e-3) -> Build:
    """Build every component of ``spec`` and measure it.

    ``parameters`` overrides the declared values (a variant). ``interference_tolerance`` is the smallest overlap
    volume, in cubic millimetres, that counts as two components interfering.
    """
    cq = _cadquery()
    values = spec.values(parameters)
    build = Build()
    for name in _build_order(spec.components):
        node = spec.components[name]
        try:
            # ``build.components`` is what a ``mate`` node reads to place itself against another component, which
            # is why the components are built in dependency order rather than in the order they were written
            workplane = _build_node(cq, values, node, name, build.components)
            shape = _shape_of(cq, workplane)
            volume = float(shape.Volume())
            area = float(shape.Area())
            box = shape.BoundingBox()
            solids = shape.Solids()
            component = BuiltComponent(
                name=name, shape=shape, volume=volume, area=area,
                bbox=(float(box.xlen), float(box.ylen), float(box.zlen)),
                n_solids=len(solids),
                valid=bool(shape.isValid()),
                # a bounded region, not a surface: OCC's Solids() for a shape that is really a shell or a face is
                # empty, so this is what separates a part from a skin. ``Shape.Closed()`` is the topology flag and
                # is False for every solid, so it is not the question being asked here.
                closed=bool(solids) and all(s.ShapeType() == "Solid" for s in solids),
            )
        except BuildError:
            raise
        except Exception as exc:  # noqa: BLE001 -- the kernel's message is what the repair prompt needs
            raise BuildError(f"component {name!r}: the CAD kernel failed to build the part: {exc}") from exc
        build.components[name] = component

    names = list(build.components)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            a, b = build.components[first], build.components[second]
            overlap = _overlap_volume(cq, a.shape, b.shape)
            if overlap > interference_tolerance:
                build.interferences.append((first, second, overlap))

    build.measurements = _measurements(build)
    return build


#: OCC reports a lofted face 2e-7 mm long beyond the section it was built to, and a constraint that reads
#: ``bbox_z <= 100`` must not fail on that digit. Measurements are rounded here, once, and the round is stated.
_MEASURE_DIGITS = 6


def _r(value: float) -> float:
    return round(float(value), _MEASURE_DIGITS)


def _measurements(build: Build) -> dict[str, float]:
    comps = build.components.values()
    if not comps:
        return {}
    xmin = ymin = zmin = float("inf")
    xmax = ymax = zmax = float("-inf")
    for c in comps:
        box = c.shape.BoundingBox()
        xmin, xmax = min(xmin, box.xmin), max(xmax, box.xmax)
        ymin, ymax = min(ymin, box.ymin), max(ymax, box.ymax)
        zmin, zmax = min(zmin, box.zmin), max(zmax, box.zmax)
    out: dict[str, float] = {
        "volume": _r(sum(c.volume for c in comps)),
        "area": _r(sum(c.area for c in comps)),
        "bbox_x": _r(xmax - xmin), "bbox_y": _r(ymax - ymin), "bbox_z": _r(zmax - zmin),
        "n_parts": float(len(build.components)),
        "n_solids": float(sum(c.n_solids for c in comps)),
        "n_interferences": float(len(build.interferences)),
    }
    for name, c in build.components.items():
        out[f"{name}_volume"] = _r(c.volume)
        out[f"{name}_bbox_x"], out[f"{name}_bbox_y"], out[f"{name}_bbox_z"] = (_r(v) for v in c.bbox)
        out[f"{name}_n_solids"] = float(c.n_solids)
        box = c.shape.BoundingBox()   # the component where it was built, not where it started
        out[f"{name}_x_min"], out[f"{name}_x_max"] = _r(box.xmin), _r(box.xmax)
        out[f"{name}_y_min"], out[f"{name}_y_max"] = _r(box.ymin), _r(box.ymax)
        out[f"{name}_z_min"], out[f"{name}_z_max"] = _r(box.zmin), _r(box.zmax)
    return out


def _overlap_volume(cq, a, b) -> float:
    """Volume two components share; zero when they do not touch or the boolean comes back empty."""
    try:
        box_a, box_b = a.BoundingBox(), b.BoundingBox()
        if (box_a.xmax <= box_b.xmin or box_b.xmax <= box_a.xmin or box_a.ymax <= box_b.ymin
                or box_b.ymax <= box_a.ymin or box_a.zmax <= box_b.zmin or box_b.zmax <= box_a.zmin):
            return 0.0                              # disjoint boxes: skip the boolean, it cannot overlap
        common = a.intersect(b)
        if common is None or not common.Solids():
            return 0.0
        return float(common.Volume())
    except Exception:  # noqa: BLE001 -- an empty intersection raises in OCC; no volume is the same answer
        return 0.0


def _shape_of(cq, workplane):
    values = workplane.vals()
    if not values:
        raise BuildError("the operation produced nothing")
    if len(values) == 1:
        return values[0]
    return cq.Compound.makeCompound(values)


def _num(values: Mapping[str, float], arg: Any) -> float:
    if isinstance(arg, str):
        return float(values[arg])
    return float(arg)


def _build_node(cq, values: Mapping[str, float], node: Mapping[str, Any], path: str, built: Mapping[str, Any] = ()):
    """One validated node to a ``cadquery.Workplane``. ``path`` only exists so an error can say where.

    ``built`` is the components built so far, which is what a ``mate`` node reads to place itself against another
    component; :func:`_build_order` is what guarantees the one it names is already there.
    """
    op = node["op"]
    try:
        if op == "box":
            return cq.Workplane("XY").box(_num(values, node["length"]), _num(values, node["width"]),
                                          _num(values, node["height"]))
        if op == "cylinder":
            return cq.Workplane("XY").circle(_num(values, node["diameter"]) / 2).extrude(_num(values, node["height"]))
        if op == "tube":
            outer = _num(values, node["outer_diameter"]) / 2
            inner = _num(values, node["inner_diameter"]) / 2
            return cq.Workplane("XY").circle(outer).circle(inner).extrude(_num(values, node["height"]))
        if op == "sphere":
            return cq.Workplane("XY").sphere(_num(values, node["diameter"]) / 2)
        if op == "cone":
            bottom = _num(values, node["bottom_diameter"]) / 2
            top = _num(values, node["top_diameter"]) / 2
            height = _num(values, node["height"])
            return cq.Workplane("XY").circle(bottom).workplane(offset=height).circle(top).loft()
        if op == "prism":
            pts = [(float(x), float(y)) for x, y in node["points"]]
            return cq.Workplane("XY").polyline(pts).close().extrude(_num(values, node["height"]))
        if op == "union":
            parts = [_build_node(cq, values, p, f"{path}.parts[{i}]", built) for i, p in enumerate(node["parts"])]
            return _fold(parts, "union")
        if op == "cut":
            parts = [_build_node(cq, values, p, f"{path}.parts[{i}]", built) for i, p in enumerate(node["parts"])]
            # Workplane.cut accepts one tool; later positional arguments are clean/tol,
            # not additional tools. Apply every IR cutter explicitly (including overlaps).
            result = parts[0]
            for cutter in parts[1:]:
                result = result.cut(cutter)
            return result
        if op == "intersect":
            parts = [_build_node(cq, values, p, f"{path}.parts[{i}]", built) for i, p in enumerate(node["parts"])]
            return _fold(parts, "intersect")
        if op == "translate":
            part = _build_node(cq, values, node["part"], f"{path}.part", built)
            return part.translate((_num(values, node.get("x", 0.0)), _num(values, node.get("y", 0.0)),
                                   _num(values, node.get("z", 0.0))))
        if op == "rotate":
            part = _build_node(cq, values, node["part"], f"{path}.part", built)
            axis = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[node.get("axis", "z")]
            return part.rotate((0, 0, 0), axis, _num(values, node["angle"]))
        if op == "fillet":
            part = _build_node(cq, values, node["part"], f"{path}.part", built)
            return part.edges().fillet(_num(values, node["radius"]))
        if op == "chamfer":
            part = _build_node(cq, values, node["part"], f"{path}.part", built)
            return part.edges().chamfer(_num(values, node["distance"]))
        if op == "linear_pattern":
            return _linear_pattern(cq, values, node, path, built)
        if op == "circular_pattern":
            return _circular_pattern(cq, values, node, path, built)
        if op == "sweep":
            return _sweep(cq, values, node)
        if op == "loft":
            return _loft(cq, values, node)
        if op == "mate":
            return _mate(cq, values, node, path, built)
    except BuildError:
        raise
    except Exception as exc:  # noqa: BLE001 -- re-raised with the path that the kernel's message lacks
        raise BuildError(f"{path}: operation {op!r} failed: {exc}") from exc
    raise BuildError(f"{path}: operation {op!r} is in the catalogue but has no executor")  # pragma: no cover


def _fold(parts, how: str):
    out = parts[0]
    for other in parts[1:]:
        out = out.union(other) if how == "union" else out.intersect(other)
    return out


def _sweep(cq, values: Mapping[str, float], node: Mapping[str, Any]):
    """A circle carried along a polyline or a helix -- the path's own tangent decides each section's plane."""
    radius = _num(values, node["diameter"]) / 2
    spec = node["path"]
    if spec["kind"] == "polyline":
        points = [tuple(_num(values, c) for c in (list(p) + [0.0, 0.0, 0.0])[:3]) for p in spec["points"]]
        path_wire = cq.Wire.makePolygon([cq.Vector(*p) for p in points])
        start, tangent = path_wire.positionAt(0), path_wire.tangentAt(0)
    else:
        pitch, turns, helix_radius = (_num(values, spec["pitch"]), _num(values, spec["turns"]),
                                      _num(values, spec["radius"]))
        path_wire = cq.Wire.makeHelix(pitch=pitch, height=pitch * turns, radius=helix_radius)
        start, tangent = path_wire.positionAt(0), path_wire.tangentAt(0)
    # the profile sits at the path's start, on the plane whose normal is the path's own tangent there
    normal = cq.Vector(tangent.x, tangent.y, tangent.z).normalized()
    reference = cq.Vector(1, 0, 0) if abs(normal.x) < 0.9 else cq.Vector(0, 0, 1)
    x_dir = normal.cross(reference).normalized()
    plane = cq.Plane(origin=cq.Vector(start.x, start.y, start.z), xDir=x_dir, normal=normal)
    return cq.Workplane(plane).circle(radius).sweep(path_wire, isFrenet=True)


def _loft(cq, values: Mapping[str, float], node: Mapping[str, Any]):
    """A solid through the sections; ``ruled`` gives straight sides, smooth gives B-spline surfaces."""
    workplane = None
    previous_z = 0.0
    for section in node["sections"]:
        z = _num(values, section["z"])
        if workplane is None:
            workplane = cq.Workplane("XY")
        elif abs(z - previous_z) > 1e-12:
            workplane = workplane.workplane(offset=z - previous_z)
        if "diameter" in section:
            workplane = workplane.circle(_num(values, section["diameter"]) / 2)
        else:
            points = [(float(x), float(y)) for x, y in section["points"]]
            workplane = workplane.polyline(points).close()
        previous_z = z
    solid = workplane.loft(ruled=bool(node.get("ruled", False)))
    # a loft that starts above z = 0 was built there; bring the whole solid back down to the sections' own z
    first_z = _num(values, node["sections"][0]["z"])
    return solid.translate((0, 0, first_z)) if abs(first_z) > 1e-12 else solid


def _mate(cq, values: Mapping[str, float], node: Mapping[str, Any], path: str, built: Mapping[str, Any]):
    """The part sits on the named component's top face, centred on it in x and y."""
    target = built.get(node["to"])
    if target is None:
        raise BuildError(f"{path}: mate names {node['to']!r}, which has not been built "
                         f"(built: {sorted(built)})")
    part = _build_node(cq, values, node["part"], f"{path}.part", built)
    mine, theirs = part.val().BoundingBox(), target.shape.BoundingBox()
    gap = _num(values, node.get("gap", 0.0))
    dx = (theirs.xmin + theirs.xmax) / 2 - (mine.xmin + mine.xmax) / 2
    dy = (theirs.ymin + theirs.ymax) / 2 - (mine.ymin + mine.ymax) / 2
    dz = theirs.zmax + gap - mine.zmin
    return part.translate((dx, dy, dz))


def _build_order(components: Mapping[str, Any]) -> list[str]:
    """The components in dependency order: a ``mate`` names another component, which must be built first."""
    dependencies = {name: set(_mated_components(node)) for name, node in components.items()}
    order: list[str] = []
    state: dict[str, str] = {}

    def visit(name: str, trail: tuple[str, ...]) -> None:
        if state.get(name) == "done":
            return
        if state.get(name) == "open":
            raise BuildError(f"the components mate in a cycle: {' -> '.join((*trail, name))}")
        state[name] = "open"
        for dependency in sorted(dependencies.get(name, ())):
            if dependency not in components:
                raise BuildError(f"component {name!r} mates to {dependency!r}, which is not a component "
                                 f"({sorted(components)})")
            visit(dependency, (*trail, name))
        state[name] = "done"
        order.append(name)

    for name in components:
        visit(name, ())
    return order


def _mated_components(node: Any) -> list[str]:
    """Every component a node tree mates to, at any depth."""
    found: list[str] = []
    if isinstance(node, Mapping):
        if node.get("op") == "mate" and isinstance(node.get("to"), str):
            found.append(node["to"])
        for value in node.values():
            found.extend(_mated_components(value))
    elif isinstance(node, (list, tuple)):
        for item in node:
            found.extend(_mated_components(item))
    return found


def _linear_pattern(cq, values: Mapping[str, float], node: Mapping[str, Any], path: str, built=()):
    count = int(round(_num(values, node["count"])))
    spacing = _num(values, node["spacing"])
    axis = node.get("direction", "x")
    step = {"x": (spacing, 0.0, 0.0), "y": (0.0, spacing, 0.0), "z": (0.0, 0.0, spacing)}[axis]
    return _copies(_build_node(cq, values, node["part"], f"{path}.part", built), count, lambda i: (
        (i * step[0], i * step[1], i * step[2]), None))


def _circular_pattern(cq, values: Mapping[str, float], node: Mapping[str, Any], path: str, built=()):
    count = int(round(_num(values, node["count"])))
    radius = _num(values, node["radius"])
    axis = node.get("axis", "z")
    total = _num(values, node.get("total_angle", 360.0))
    closed = abs(total - 360.0) < 1e-9
    # a full circle divides into count steps; an arc puts a copy at each end, so count - 1 steps
    step = total / count if closed else (total / (count - 1) if count > 1 else 0.0)
    base = _build_node(cq, values, node["part"], f"{path}.part", built)
    # each copy sits on the circle in the plane normal to the axis and is turned about that axis to follow it
    plane = {"z": ((radius, 0.0, 0.0), (0, 0, 1)), "x": ((0.0, radius, 0.0), (1, 0, 0)),
             "y": ((0.0, 0.0, radius), (0, 1, 0))}[axis]
    offset, direction = plane

    def placement(i: int):
        angle = i * step
        return offset, (angle, direction)

    return _copies(base, count, placement)


def _copies(base, count: int, placement):
    """``count`` placements of ``base`` unioned into one workplane."""
    out = None
    for i in range(count):
        offset, rotation = placement(i)
        copy = base.translate(offset)
        if rotation is not None:
            angle, direction = rotation
            copy = copy.rotate((0, 0, 0), direction, angle)
        out = copy if out is None else out.union(copy)
    return out


def export_build(build: Build, out_dir: str | Path, *, formats: tuple[str, ...] = ("step", "stl"),
                 stem: str = "part", tolerance: float = 0.05, angular_tolerance: float = 0.1) -> dict[str, str]:
    """Write the built components to disk. Returns ``{key: path}`` for every file written.

    ``step`` is the real B-rep solid; ``stl`` is a triangle mesh of the same shape at ``tolerance`` millimetres and
    ``angular_tolerance`` radians (0.05 mm by default). The two numbers are the mesh's density: a 16 mm coil of eight
    turns is 15 MB of STL at 0.05 mm and about a tenth of that at 0.4 mm, which matters when the file has to travel
    (a browser view, a report) and not at all when it is going to a mesher. A build with more than one component also
    writes ``<stem>_assembly.step`` with every component in its place.
    """
    cq = _cadquery()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    export = cq.exporters.export
    for name, component in build.components.items():
        for fmt in formats:
            path = out / f"{stem}_{name}.{fmt}"
            if fmt == "stl":
                export(component.shape, str(path), tolerance=tolerance, angularTolerance=angular_tolerance)
            else:
                export(component.shape, str(path))
            written[f"{name}.{fmt}"] = str(path)
    if len(build.components) > 1 and "step" in formats:
        path = out / f"{stem}_assembly.step"
        export(build.assembly(), str(path))
        written["assembly.step"] = str(path)
    return written
