"""The geometry IR: what a language model is allowed to say, checked before any kernel sees it.

A model that writes CAD code can write anything -- the wrong part, a loop that never ends, a file it should not
touch. This module is the alternative: a fixed vocabulary of fifteen operations, a parameter table, and a set of
constraints over the measurements the build will report. The model fills in that JSON; nothing else it says reaches
the kernel.

    >>> from pinneapple_design.generative import GeometrySpec
    >>> spec = GeometrySpec.from_dict({
    ...     "parameters": {"od": {"value": 60, "unit": "mm"}, "id": {"value": 50}, "l": {"value": 200}},
    ...     "part": {"op": "tube", "outer_diameter": "od", "inner_diameter": "id", "height": "l"},
    ...     "constraints": ["volume < 200000"],
    ... })
    >>> spec.values()
    {'od': 60.0, 'id': 50.0, 'l': 200.0}
    >>> spec.components
    {'part': {'op': 'tube', 'outer_diameter': 'od', 'inner_diameter': 'id', 'height': 'l'}}

Two rules do the safety work, and both are cheap to state:

* **Every number is a literal or the name of a declared parameter.** A dimension cannot be smuggled in as an
  expression, a variable that is not in the table is refused by name, and a part whose ``outer_diameter`` is not
  larger than its ``inner_diameter`` is refused before the kernel is asked to build a negative-thickness pipe.
* **Every operation is in :data:`VOCABULARY`, with the arguments it takes and nothing else.** A model that invents
  ``"op": "sweep_along_path"`` is refused exactly like one that invents a parameter, and the refusal names the
  operation and the catalogue.

What is not here, and is not faked: assemblies with mates, sweeps and lofts along a path, NURBS surfaces, and
drawing interpretation. A part that needs one of those is out of scope for this IR today, and the prompt tells the
model so rather than letting it approximate with primitives it has.
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "Arg", "Operation", "VOCABULARY", "SpecError", "Parameter", "GeometrySpec",
    "MEASUREMENT_NAMES", "vocabulary_prompt", "validate_node",
]

#: the measurements every build reports; a constraint may use these and the per-component ones
#: (``<component>_volume``, ``<component>_bbox_x``, ``<component>_z_min``, ...) -- nothing else, so a typo is caught
#: here and not at the gate. ``bbox_*`` is a size and ``*_min``/``*_max`` is a position, which is what a request
#: stating where a feature sits has to be checked against.
MEASUREMENT_NAMES: tuple[str, ...] = (
    "volume", "area", "bbox_x", "bbox_y", "bbox_z",
    "n_parts", "n_solids", "n_interferences",
)
_COMPONENT_MEASUREMENTS: tuple[str, ...] = (
    "volume", "bbox_x", "bbox_y", "bbox_z", "n_solids",
    "x_min", "x_max", "y_min", "y_max", "z_min", "z_max",
)

_MAX_DEPTH = 8
_MAX_NODES = 256
_SPEC_KEYS = {"parameters", "components", "part", "constraints", "missing", "units"}


class SpecError(ValueError):
    """A specification the kernel will not be asked to build, with every problem found instead of the first.

    The list matters for the repair loop: a model given one error at a time spends an attempt on each, and an
    attempt is a paid call. ``problems`` is what the repair prompt shows it.
    """

    def __init__(self, problems: str | list[str]) -> None:
        self.problems: list[str] = [problems] if isinstance(problems, str) else list(problems)
        super().__init__("; ".join(self.problems) if len(self.problems) == 1
                         else "; ".join([f"the specification has {len(self.problems)} problems:",
                                         *self.problems]))


# --------------------------------------------------------------------------- the vocabulary
@dataclass(frozen=True)
class Arg:
    """One argument of one operation: what it is called, what kind of value it takes, whether it may be left out."""

    name: str
    kind: str                                  # number | integer | choice | node | nodes | points
    required: bool = True
    choices: tuple[str, ...] = ()
    default: Any = None
    positive: bool = False                     # a dimension or a count: zero and below are refused
    doc: str = ""


@dataclass(frozen=True)
class Operation:
    """One operation the model may name, and the arguments it takes -- no others."""

    name: str
    summary: str
    args: tuple[Arg, ...] = ()

    @property
    def arg(self) -> dict[str, Arg]:
        return {a.name: a for a in self.args}


VOCABULARY: dict[str, Operation] = {op.name: op for op in (
    Operation("box", "a rectangular block centred on the origin", (
        Arg("length", "number", positive=True, doc="extent along x"),
        Arg("width", "number", positive=True, doc="extent along y"),
        Arg("height", "number", positive=True, doc="extent along z"),
    )),
    Operation("cylinder", "a solid cylinder standing on the plane z = 0", (
        Arg("diameter", "number", positive=True),
        Arg("height", "number", positive=True),
    )),
    Operation("tube", "a hollow cylinder (a pipe) standing on z = 0, wall = (outer - inner) / 2", (
        Arg("outer_diameter", "number", positive=True),
        Arg("inner_diameter", "number", positive=True),
        Arg("height", "number", positive=True),
    )),
    Operation("sphere", "a sphere centred on the origin", (Arg("diameter", "number", positive=True),)),
    Operation("cone", "a cone, or a truncated cone, standing on z = 0", (
        Arg("bottom_diameter", "number", positive=True),
        Arg("top_diameter", "number", positive=True),
        Arg("height", "number", positive=True),
    )),
    Operation("prism", "a closed polygon in the XY plane, extruded along z from z = 0", (
        Arg("points", "points", doc="three or more [x, y] corners, in order, in mm"),
        Arg("height", "number", positive=True),
    )),
    Operation("union", "the parts as one solid", (Arg("parts", "nodes"),)),
    Operation("cut", "parts[0] with every later part removed from it", (Arg("parts", "nodes"),)),
    Operation("intersect", "only the volume common to every part", (Arg("parts", "nodes"),)),
    Operation("translate", "a part moved by (x, y, z)", (
        Arg("part", "node"),
        Arg("x", "number", required=False, default=0.0),
        Arg("y", "number", required=False, default=0.0),
        Arg("z", "number", required=False, default=0.0),
    )),
    Operation("rotate", "a part rotated about an axis through the origin", (
        Arg("part", "node"),
        Arg("angle", "number", doc="in degrees, counter-clockwise about the axis"),
        Arg("axis", "choice", required=False, default="z", choices=("x", "y", "z")),
    )),
    Operation("fillet", "every edge of a part rounded", (
        Arg("part", "node"), Arg("radius", "number", positive=True),
    )),
    Operation("chamfer", "every edge of a part cut at 45 degrees", (
        Arg("part", "node"), Arg("distance", "number", positive=True),
    )),
    Operation("linear_pattern", "count copies of a part, spacing apart, the first at the part's own position", (
        Arg("part", "node"),
        Arg("count", "integer", positive=True),
        Arg("spacing", "number", positive=True),
        Arg("direction", "choice", required=False, default="x", choices=("x", "y", "z")),
    )),
    Operation("circular_pattern", "count copies of a part on a circle of the given radius, each turned to follow it",
            (
        Arg("part", "node"),
        Arg("count", "integer", positive=True),
        Arg("radius", "number", positive=True, doc="pitch-circle radius from the axis"),
        Arg("axis", "choice", required=False, default="z", choices=("x", "y", "z")),
        Arg("total_angle", "number", required=False, default=360.0, positive=True,
            doc="360 closes the circle; less spreads the copies over an arc"),
    )),
    Operation("sweep", "a circular cross-section carried along a path: a pipe bend, a coil, a vane", (
        Arg("diameter", "number", positive=True, doc="diameter of the cross-section"),
        Arg("path", "path", doc='{"kind": "polyline", "points": [[x, y, z], ...]} or '
                                 '{"kind": "helix", "radius": r, "pitch": p, "turns": n}'),
    )),
    Operation("loft", "a solid through a stack of sections: straight sides (ruled) or B-spline surfaces (smooth)", (
        Arg("sections", "sections", doc='[{"z": 0, "diameter": 100}, {"z": 80, "diameter": 40}, ...], or a section '
                                         'given as {"z": z, "points": [[x, y], ...]}'),
        Arg("ruled", "flag", required=False, default=False, doc="true joins the sections with straight lines"),
    )),
    Operation("mate", "a planar mate against another component: the part sits on that component's top face, "
                      "centred on it in x and y", (
        Arg("part", "node"),
        Arg("to", "component", doc="the name of another component of this specification"),
        Arg("gap", "number", required=False, default=0.0, doc="clearance between the two faces"),
    )),
)}


def vocabulary_prompt() -> str:
    """The vocabulary as the model reads it -- generated from :data:`VOCABULARY`, so the prompt cannot drift from
    what the validator accepts."""
    lines = []
    for op in VOCABULARY.values():
        args = []
        for a in op.args:
            shown = f'"{a.name}": {a.kind}'
            if a.choices:
                shown += " one of " + "|".join(a.choices)
            if not a.required:
                shown += f" (optional, default {a.default!r})"
            if a.positive:
                shown += " > 0"
            if a.doc:
                shown += f" -- {a.doc}"
            args.append(shown)
        lines.append(f'- "{op.name}": {op.summary}\n    {{{", ".join(args)}}}')
    return "\n".join(lines)


# --------------------------------------------------------------------------- parameters and the spec
@dataclass(frozen=True)
class Parameter:
    """A dimension with its value, unit, the range a variant may take it over, and the words it came from."""

    name: str
    value: float
    unit: str = "mm"
    low: float | None = None
    high: float | None = None
    quote: str = ""

    def __post_init__(self) -> None:
        if not math.isfinite(self.value):
            raise SpecError(f"parameter {self.name!r}: value {self.value!r} is not a finite number")
        if (self.low is None) != (self.high is None):
            raise SpecError(f"parameter {self.name!r}: give both low and high, or neither")
        if self.low is not None:
            if not (math.isfinite(self.low) and math.isfinite(self.high)):  # type: ignore[arg-type]
                raise SpecError(f"parameter {self.name!r}: low and high must be finite")
            if self.low >= self.high:  # type: ignore[operator]
                raise SpecError(f"parameter {self.name!r}: low {self.low} is not below high {self.high}")

    @property
    def varies(self) -> bool:
        return self.low is not None and self.high is not None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"value": self.value, "unit": self.unit}
        if self.varies:
            out["low"], out["high"] = self.low, self.high
        if self.quote:
            out["quote"] = self.quote
        return out

    @classmethod
    def from_dict(cls, name: str, data: Any) -> Parameter:
        if isinstance(data, (int, float)) and not isinstance(data, bool):
            return cls(name=name, value=float(data))
        if not isinstance(data, Mapping):
            raise SpecError(f"parameter {name!r}: expected a number or {{'value': ...}}, got {type(data).__name__}")
        unknown = set(data) - {"value", "unit", "low", "high", "quote"}
        if unknown:
            raise SpecError(f"parameter {name!r}: unknown keys {sorted(unknown)} (allowed: value, unit, low, high, quote)")
        if "value" not in data:
            raise SpecError(f"parameter {name!r}: no value")
        value = data["value"]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SpecError(f"parameter {name!r}: value {value!r} is not a number")
        low = data.get("low")
        high = data.get("high")
        for label, v in (("low", low), ("high", high)):
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float))):
                raise SpecError(f"parameter {name!r}: {label} {v!r} is not a number")
        return cls(name=name, value=float(value), unit=str(data.get("unit", "mm")),
                   low=None if low is None else float(low), high=None if high is None else float(high),
                   quote=str(data.get("quote", "")))


@dataclass(frozen=True)
class GeometrySpec:
    """A part (or several components) as operations, parameters and constraints -- what the model returns.

    ``missing`` is not an error path: it is where the model records the requirements the request did not state and
    the assumption it made instead. A specification that needed an assumption is still buildable; one that hides
    the assumption is not trustworthy, so the field is carried into the result and the report.
    """

    parameters: Mapping[str, Parameter]
    components: Mapping[str, dict[str, Any]]
    constraints: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    units: str = "mm"

    # -- the values the executor uses ---------------------------------------------------------------
    def values(self, overrides: Mapping[str, float] | None = None) -> dict[str, float]:
        """Every parameter's number, with ``overrides`` applied (a variant), refusing a name that is not declared."""
        out = {name: p.value for name, p in self.parameters.items()}
        for name, value in (overrides or {}).items():
            if name not in out:
                raise SpecError(f"override for {name!r}, which the specification does not declare "
                                f"(declared: {sorted(out)})")
            out[name] = float(value)
        return out

    def measurement_names(self) -> set[str]:
        """The names a constraint may use: the global measurements plus the per-component ones."""
        names = set(MEASUREMENT_NAMES)
        for component in self.components:
            names |= {f"{component}_{m}" for m in _COMPONENT_MEASUREMENTS}
        return names

    # -- serialisation ------------------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """The specification as the model wrote it, ready to be sent back for a repair or written to disk."""
        out: dict[str, Any] = {
            "parameters": {name: p.to_dict() for name, p in self.parameters.items()},
            "components": {name: node for name, node in self.components.items()},
            "constraints": list(self.constraints),
            "missing": list(self.missing),
            "units": self.units,
        }
        return out

    def json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @property
    def varies(self) -> dict[str, Parameter]:
        """The parameters that carry a range, i.e. the ones a variant may move."""
        return {name: p for name, p in self.parameters.items() if p.varies}

    # -- construction -------------------------------------------------------------------------------
    @classmethod
    def from_dict(cls, data: Any) -> GeometrySpec:
        """Validate a model's answer and return the specification it describes, or raise :class:`SpecError`.

        Validation is complete before anything is built: every problem the answer has is reported together, in the
        order a reader would fix them (top-level shape, parameters, components, constraints).
        """
        if not isinstance(data, Mapping):
            raise SpecError(f"the specification must be a JSON object, got {type(data).__name__}")
        unknown = set(data) - _SPEC_KEYS
        if unknown:
            raise SpecError(f"unknown top-level keys {sorted(unknown)} "
                            f"(allowed: {sorted(_SPEC_KEYS)}; a single part may be given as 'part')")

        problems: list[str] = []
        parameters: dict[str, Parameter] = {}
        raw_parameters = data.get("parameters") or {}
        if not isinstance(raw_parameters, Mapping):
            problems.append(f"'parameters' must be an object, got {type(raw_parameters).__name__}")
            raw_parameters = {}
        for name, raw in raw_parameters.items():
            try:
                parameters[str(name)] = Parameter.from_dict(str(name), raw)
            except SpecError as exc:
                problems.extend(str(exc).split("; "))

        components: dict[str, dict[str, Any]] = {}
        raw_components: Any = data.get("components")
        if raw_components is not None:
            if not isinstance(raw_components, Mapping) or not raw_components:
                problems.append("'components' must be a non-empty object of name -> operation")
                raw_components = {}
            components = {str(k): v for k, v in raw_components.items()}
        elif data.get("part") is not None:
            components = {"part": data["part"]}
        else:
            problems.append("the specification has neither 'part' nor 'components': there is nothing to build")
        if data.get("components") is not None and data.get("part") is not None:
            problems.append("give 'part' or 'components', not both")

        for component, node in components.items():
            if not _is_name(component):
                problems.append(f"component name {component!r} is not a plain identifier "
                                f"(letters, digits and underscores; constraints refer to it by name)")
            try:
                validate_node(node, parameters=set(parameters), components=set(components),
                              path=f"components.{component}")
            except SpecError as exc:
                problems.extend(str(exc).split("; "))

        constraints: list[str] = []
        raw_constraints = data.get("constraints") or []
        if not isinstance(raw_constraints, (list, tuple)):
            problems.append(f"'constraints' must be a list of expressions, got {type(raw_constraints).__name__}")
            raw_constraints = []
        names = set(MEASUREMENT_NAMES) | {f"{c}_{m}" for c in components for m in _COMPONENT_MEASUREMENTS}
        for expr in raw_constraints:
            if not isinstance(expr, str):
                problems.append(f"constraint {expr!r} is not a string")
                continue
            from pinneapple_data.expressions import names_in

            try:
                used = names_in(expr)
            except Exception as exc:  # noqa: BLE001 -- an expression that cannot be parsed is a problem, not a crash
                problems.append(f"constraint {expr!r} does not parse: {exc}")
                continue
            unknown_names = sorted(used - names)
            if unknown_names:
                problems.append(f"constraint {expr!r} uses {unknown_names}, which no build reports "
                                f"(known: {sorted(names)})")
            constraints.append(expr)

        missing = data.get("missing") or []
        if not isinstance(missing, (list, tuple)) or any(not isinstance(m, str) for m in missing):
            problems.append("'missing' must be a list of strings")
            missing = []

        units = str(data.get("units", "mm"))
        if units not in ("mm", "m", "cm", "in"):
            problems.append(f"units {units!r} is not one of mm, cm, m, in")

        if problems:
            raise SpecError(problems)
        return cls(parameters=parameters, components=components, constraints=tuple(constraints),
                   missing=tuple(missing), units=units)


# --------------------------------------------------------------------------- node validation
def validate_node(node: Any, *, parameters: set[str], components: set[str] | None = None,
                  path: str = "part", _depth: int = 0, _count: list[int] | None = None) -> None:
    """Check one operation node and everything nested inside it, naming the path to whatever is wrong."""
    count = _count if _count is not None else [0]
    count[0] += 1
    if count[0] > _MAX_NODES:
        raise SpecError(f"{path}: more than {_MAX_NODES} operations; express repetition as a pattern, not as copies")
    if _depth > _MAX_DEPTH:
        raise SpecError(f"{path}: nested deeper than {_MAX_DEPTH} operations")
    if not isinstance(node, Mapping):
        raise SpecError(f"{path}: expected an operation object, got {type(node).__name__}")
    op_name = node.get("op")
    if not isinstance(op_name, str):
        raise SpecError(f"{path}: no 'op' (one of {sorted(VOCABULARY)})")
    op = VOCABULARY.get(op_name)
    if op is None:
        raise SpecError(f"{path}: operation {op_name!r} is not in the catalogue (one of {sorted(VOCABULARY)})")
    allowed = op.arg
    unknown = set(node) - {"op"} - set(allowed)
    if unknown:
        raise SpecError(f"{path}: operation {op_name!r} does not take {sorted(unknown)} "
                        f"(it takes {sorted(allowed)})")
    problems: list[str] = []
    for name, arg in allowed.items():
        if name not in node:
            if arg.required:
                problems.append(f"{path}: operation {op_name!r} needs {name!r} ({arg.kind})")
            continue
        try:
            _validate_arg(op_name, arg, node[name], parameters=parameters, components=components or set(),
                          path=f"{path}.{name}", depth=_depth, count=count)
        except SpecError as exc:
            problems.extend(str(exc).split("; "))
    # cross-argument rules the kernel would otherwise discover by building something wrong
    problems.extend(_cross_checks(op_name, node, path))
    if problems:
        raise SpecError(problems)


def _validate_arg(op_name: str, arg: Arg, value: Any, *, parameters: set[str], components: set[str], path: str,
                  depth: int, count: list[int]) -> None:
    if arg.kind == "number":
        _number(value, arg, parameters=parameters, path=path)
    elif arg.kind == "flag":
        if not isinstance(value, bool):
            raise SpecError(f"{path}: {op_name}.{arg.name} must be true or false, got {value!r}")
    elif arg.kind == "component":
        if not isinstance(value, str):
            raise SpecError(f"{path}: {op_name}.{arg.name} names another component, got {value!r}")
        if components and value not in components:
            raise SpecError(f"{path}: {op_name}.{arg.name} names {value!r}, which is not one of the components "
                            f"({sorted(components)})")
    elif arg.kind == "path":
        _path(value, parameters=parameters, path=path)
    elif arg.kind == "sections":
        _sections(value, parameters=parameters, path=path)
    elif arg.kind == "integer":
        if isinstance(value, str) and value in parameters:
            return                                   # a declared parameter may carry the count
        if isinstance(value, bool) or not isinstance(value, int):
            raise SpecError(f"{path}: {op_name}.{arg.name} must be a whole number, got {value!r}")
        if arg.positive and value <= 0:
            raise SpecError(f"{path}: {op_name}.{arg.name} must be > 0, got {value}")
    elif arg.kind == "choice":
        if not isinstance(value, str) or value not in arg.choices:
            raise SpecError(f"{path}: {op_name}.{arg.name} must be one of {list(arg.choices)}, got {value!r}")
    elif arg.kind == "node":
        validate_node(value, parameters=parameters, components=components, path=path, _depth=depth + 1,
                      _count=count)
    elif arg.kind == "nodes":
        if not isinstance(value, (list, tuple)) or not value:
            raise SpecError(f"{path}: {op_name}.{arg.name} must be a non-empty list of operations")
        if op_name in ("cut", "intersect") and len(value) < 2:
            raise SpecError(f"{path}: {op_name} needs at least two parts (got {len(value)})")
        for i, child in enumerate(value):
            validate_node(child, parameters=parameters, components=components, path=f"{path}[{i}]",
                          _depth=depth + 1, _count=count)
    elif arg.kind == "points":
        if not isinstance(value, (list, tuple)) or len(value) < 3:
            raise SpecError(f"{path}: {op_name}.{arg.name} needs at least three [x, y] corners")
        for i, point in enumerate(value):
            if (not isinstance(point, (list, tuple)) or len(point) != 2
                    or any(isinstance(c, bool) or not isinstance(c, (int, float)) for c in point)):
                raise SpecError(f"{path}[{i}]: expected [x, y] in mm, got {point!r}")
    else:  # pragma: no cover - a vocabulary entry with an unknown kind is a library bug, not a model error
        raise SpecError(f"{path}: argument kind {arg.kind!r} is not implemented")


def _number(value: Any, arg: Arg, *, parameters: set[str], path: str) -> float:
    """A literal, or the name of a declared parameter. Anything else is refused, with the declared names listed."""
    if isinstance(value, str):
        if value not in parameters:
            raise SpecError(f"{path}: {value!r} is not a declared parameter (declared: {sorted(parameters)})")
        return 0.0
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SpecError(f"{path}: expected a number or the name of a parameter, got {value!r}")
    if not math.isfinite(float(value)):
        raise SpecError(f"{path}: {value!r} is not a finite number")
    if arg.positive and float(value) <= 0:
        raise SpecError(f"{path}: must be > 0, got {value}")
    return float(value)


def _path(value: Any, *, parameters: set[str], path: str) -> None:
    """A sweep path: a polyline of 3-D points, or a helix described by its radius, pitch and number of turns."""
    if not isinstance(value, Mapping):
        raise SpecError(f"{path}: expected a path object, got {type(value).__name__}")
    kind = value.get("kind")
    if kind == "polyline":
        points = value.get("points")
        if not isinstance(points, (list, tuple)) or len(points) < 2:
            raise SpecError(f"{path}: a polyline path needs at least two [x, y, z] points")
        for i, point in enumerate(points):
            if (not isinstance(point, (list, tuple)) or len(point) not in (2, 3)
                    or any(isinstance(c, bool) or not isinstance(c, (int, float, str)) for c in point)):
                raise SpecError(f"{path}.points[{i}]: expected [x, y, z] (or [x, y]) in mm, got {point!r}")
        unknown = set(value) - {"kind", "points"}
        if unknown:
            raise SpecError(f"{path}: a polyline path does not take {sorted(unknown)}")
        return
    if kind == "helix":
        unknown = set(value) - {"kind", "radius", "pitch", "turns"}
        if unknown:
            raise SpecError(f"{path}: a helix path does not take {sorted(unknown)}")
        for name in ("radius", "pitch", "turns"):
            if name not in value:
                raise SpecError(f"{path}: a helix path needs {name!r}")
            _number(value[name], Arg(name, "number", positive=True), parameters=parameters, path=f"{path}.{name}")
        return
    raise SpecError(f"{path}: path kind {kind!r} is not in the catalogue (polyline, helix)")


def _sections(value: Any, *, parameters: set[str], path: str) -> None:
    """A loft's sections: at least two, each a circle or a polygon at its own z."""
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        raise SpecError(f"{path}: a loft needs at least two sections")
    previous: float | None = None
    for i, section in enumerate(value):
        where = f"{path}[{i}]"
        if not isinstance(section, Mapping):
            raise SpecError(f"{where}: expected a section object, got {type(section).__name__}")
        unknown = set(section) - {"z", "diameter", "points"}
        if unknown:
            raise SpecError(f"{where}: a section does not take {sorted(unknown)} (it takes z and diameter, or z "
                            f"and points)")
        if "z" not in section:
            raise SpecError(f"{where}: a section needs its z")
        _number(section["z"], Arg("z", "number"), parameters=parameters, path=f"{where}.z")
        if previous is not None and isinstance(section["z"], (int, float)) and section["z"] < previous:
            raise SpecError(f"{where}: sections must rise in z ({section['z']:g} is below the previous section)")
        previous = float(section["z"]) if isinstance(section["z"], (int, float)) else previous
        has_diameter, has_points = "diameter" in section, "points" in section
        if has_diameter == has_points:
            raise SpecError(f"{where}: a section is either a circle (diameter) or a polygon (points), not both "
                            f"and not neither")
        if has_diameter:
            _number(section["diameter"], Arg("diameter", "number", positive=True), parameters=parameters,
                    path=f"{where}.diameter")
        else:
            points = section["points"]
            if not isinstance(points, (list, tuple)) or len(points) < 3:
                raise SpecError(f"{where}: a polygon section needs at least three [x, y] corners")
            for j, point in enumerate(points):
                if (not isinstance(point, (list, tuple)) or len(point) != 2
                        or any(isinstance(c, bool) or not isinstance(c, (int, float)) for c in point)):
                    raise SpecError(f"{where}.points[{j}]: expected [x, y] in mm, got {point!r}")


def _cross_checks(op_name: str, node: Mapping[str, Any], path: str) -> list[str]:
    """Rules that relate two arguments, checked before the kernel is asked to build something impossible."""
    def num(name: str) -> float | None:
        value = node.get(name)
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None

    if op_name == "tube":
        outer, inner = num("outer_diameter"), num("inner_diameter")
        if outer is not None and inner is not None and inner >= outer:
            return [f"{path}: inner_diameter ({inner:g}) must be below outer_diameter ({outer:g}), "
                    f"otherwise the wall has no thickness"]
    if op_name == "fillet":
        radius = num("radius")
        if radius is not None and radius < 0:
            return [f"{path}: fillet radius must be >= 0"]
    return []


def _is_name(name: str) -> bool:
    return bool(name) and (name[0].isalpha() or name[0] == "_") and all(c.isalnum() or c == "_" for c in name)
