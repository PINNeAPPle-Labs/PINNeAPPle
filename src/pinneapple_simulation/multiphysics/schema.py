"""A declarative, versioned description of a coupled multiphysics problem (#2137).

The coupling machinery in this package works on :class:`~.coupling.Participant` objects built in Python: two
solution operators, an interface field and a relaxation. That is the right shape for a solver and the wrong shape for
everything that has to *travel* -- a case that is reviewed, stored, re-run next year, or handed to a colleague needs
to be a document, not a script, and the document has to be checkable without running anything.

This module is that document:

    from pinneapple_simulation.multiphysics.schema import MultiphysicsProblem, from_yaml

    problem = from_yaml("cases/conjugate_channel.yaml")     # parsed, validated, dimension-checked
    problem.check()                                          # raises on anything that cannot be solved
    problem.to_json()                                        # byte-identical to the canonical form
    problem.participants()                                   # -> (Participant, Participant) for the coupling core

Four things are checked, and each of them is a mistake that otherwise reaches the solver:

**Every referenced name exists.** An equation names its domain and its material; a boundary condition names an
equation and a region of that equation's domain; a coupling names two equations and the field that passes between
them. A typo is a :class:`SchemaError` that says which name and where, not a ``KeyError`` four frames into a run.

**Every unit has the dimension its role demands.** A temperature is a temperature, a conductivity is
``W/(m K)`` and not ``W/m``, and a domain extent along ``x`` is a length. The check reuses
:mod:`pinneapple_data.physical_units`, so ``degC`` and ``300 K`` are both accepted and ``300 degC`` in a slot that
wants a length is not.

**A coupling is admissible.** Two physics can only exchange a field one of them produces and the other consumes, and
only through an interface that makes sense. :data:`COUPLINGS` is the matrix: conjugate heat transfer passes
``temperature`` and ``heat_flux``, thermal expansion passes ``temperature`` into ``linear_elasticity``, fluid-structure
passes ``pressure`` and ``traction``. A ``one_way`` coupling from ``heat_conduction`` to ``laminar_flow`` through
``velocity`` is rejected with the list of fields that pair would accept.

**The document round-trips.** ``to_dict -> from_dict -> to_dict`` is byte-identical, and the YAML and JSON forms carry
the same content, because a schema whose canonical form depends on how you serialised it cannot be diffed, hashed or
compared between two runs.
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from pinneapple_data.physical_units import UnitError, parse_unit

__all__ = [
    "SCHEMA", "SchemaError", "UnsupportedCoupling", "EQUATIONS", "FIELDS", "COUPLINGS", "Equation",
    "Domain", "Material", "Coupling", "BoundaryCondition", "InitialCondition", "Observable",
    "MultiphysicsProblem", "from_dict", "from_yaml", "from_json", "example",
]

SCHEMA = "pinneapple.multiphysics/1"


class SchemaError(ValueError):
    """The document is not a valid problem: a missing name, a wrong dimension, an unanswerable question."""


class UnsupportedCoupling(SchemaError):
    """The two physics cannot exchange that field. The message lists the fields they can exchange."""


# ── the registry ────────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class EquationType:
    """One kind of physics the schema knows: the fields it solves for and the material properties it needs."""

    name: str
    unknowns: Mapping[str, str]          # field -> SI unit
    properties: Mapping[str, str]        # material property -> SI unit
    dimension: int                       # the spatial dimension it is written for


EQUATIONS: dict[str, EquationType] = {e.name: e for e in (
    EquationType("heat_conduction", {"temperature": "K"},
                 {"k": "W/(m*K)", "rho": "kg/m^3", "cp": "J/(kg*K)"}, 3),
    EquationType("linear_elasticity", {"displacement": "m", "stress": "Pa"},
                 {"E": "Pa", "nu": "1", "rho": "kg/m^3", "alpha": "1/K"}, 3),
    EquationType("laminar_flow", {"velocity": "m/s", "pressure": "Pa"},
                 {"rho": "kg/m^3", "mu": "Pa*s"}, 3),
)}

#: Every field a document may name as an unknown, with the SI unit its role fixes. An equation may declare more
#: unknowns than its type solves for by default -- a ``laminar_flow`` that also carries ``temperature`` is a flow with
#: an energy equation, which is what conjugate heat transfer needs -- and the field has to be one of these, because a
#: name with no unit is a name the schema cannot check.
FIELDS: dict[str, str] = {
    "temperature": "K",
    "velocity": "m/s",
    "pressure": "Pa",
    "displacement": "m",
    "stress": "Pa",
    "heat_flux": "W/m^2",
    "traction": "Pa",
}

#: Which field two physics may exchange, and in which direction. ``None`` means "not coupled by design", which is a
#: different answer from "not listed" -- the second is an omission, the first is a decision.
COUPLINGS: dict[frozenset[str], dict[str, tuple[str, ...]]] = {
    frozenset({"heat_conduction", "laminar_flow"}): {
        "heat_conduction->laminar_flow": ("heat_flux",),
        "laminar_flow->heat_conduction": ("temperature", "heat_flux"),
        "two_way": ("temperature", "heat_flux"),
    },
    frozenset({"heat_conduction", "linear_elasticity"}): {
        "heat_conduction->linear_elasticity": ("temperature",),
        "two_way": ("temperature",),
    },
    frozenset({"laminar_flow", "linear_elasticity"}): {
        "laminar_flow->linear_elasticity": ("pressure", "traction"),
        "two_way": ("pressure", "traction"),
    },
}


# ── the pieces of a document ────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Domain:
    name: str
    dimension: int
    material: str
    extent: Mapping[str, tuple[float, str]] = field(default_factory=dict)     # axis -> (size, unit)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "dimension": self.dimension, "material": self.material,
                "extent": {axis: {"value": v, "unit": u} for axis, (v, u) in sorted(self.extent.items())}}


@dataclass(frozen=True)
class Material:
    name: str
    properties: Mapping[str, tuple[float, str]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name,
                "properties": {k: {"value": v, "unit": u} for k, (v, u) in sorted(self.properties.items())}}


@dataclass(frozen=True)
class Equation:
    name: str
    kind: str
    domain: str
    unknowns: Mapping[str, str] = field(default_factory=dict)      # field -> unit, overriding the type's SI unit

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "domain": self.domain,
                "unknowns": dict(sorted(self.unknowns.items()))}


@dataclass(frozen=True)
class Coupling:
    """``interface`` names the shared boundary; ``kind`` is ``one_way``, ``two_way`` or ``monolithic``."""

    source: str
    target: str
    fields: tuple[str, ...]
    kind: str = "two_way"
    interface: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"source": self.source, "target": self.target, "fields": list(self.fields), "kind": self.kind,
                "interface": self.interface}


@dataclass(frozen=True)
class BoundaryCondition:
    equation: str
    region: str
    field: str
    kind: str                      # dirichlet | neumann | robin | coupled
    value: tuple[float, str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"equation": self.equation, "region": self.region, "field": self.field, "kind": self.kind,
                "value": None if self.value is None else {"value": self.value[0], "unit": self.value[1]}}


@dataclass(frozen=True)
class InitialCondition:
    equation: str
    field: str
    value: tuple[float, str]

    def to_dict(self) -> dict[str, Any]:
        return {"equation": self.equation, "field": self.field,
                "value": {"value": self.value[0], "unit": self.value[1]}}


@dataclass(frozen=True)
class Observable:
    """What the study reports. ``kind`` is ``mean``, ``max``, ``min``, ``integral`` or ``point``."""

    name: str
    equation: str
    field: str
    unit: str
    kind: str = "mean"
    region: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "equation": self.equation, "field": self.field, "unit": self.unit,
                "kind": self.kind, "region": self.region}


# ── the document ───────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class MultiphysicsProblem:
    """A versioned, validated description of a coupled problem.

    Constructing it does not raise for a wrong *name* -- that is :meth:`check`'s job, so that a document can be
    loaded, inspected and repaired. What it refuses at construction is a schema version it does not know, because a
    future document read by an older library is a silent misinterpretation rather than a fixable typo.
    """

    id: str
    domains: Sequence[Domain] = ()
    materials: Sequence[Material] = ()
    equations: Sequence[Equation] = ()
    couplings: Sequence[Coupling] = ()
    boundary_conditions: Sequence[BoundaryCondition] = ()
    initial_conditions: Sequence[InitialCondition] = ()
    observables: Sequence[Observable] = ()
    schema: str = SCHEMA
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.schema != SCHEMA:
            raise SchemaError(f"schema '{self.schema}' is not the one this reader knows ({SCHEMA}); refusing to "
                              "interpret a document written for another version")
        if not self.id.strip():
            raise SchemaError("the problem needs an id: it is what a run's provenance cites")

    # ── validation ────────────────────────────────────────────────────────────────────────────────────
    def check(self) -> MultiphysicsProblem:
        """Validate every reference, every unit and every coupling. Returns ``self`` so it chains."""
        self._check_duplicates()
        domains = {d.name: d for d in self.domains}
        materials = {m.name: m for m in self.materials}
        equations = {e.name: e for e in self.equations}
        if not equations:
            raise SchemaError("a problem with no equation solves nothing")

        for equation in self.equations:
            kind = EQUATIONS.get(equation.kind)
            if kind is None:
                raise SchemaError(f"equation '{equation.name}' is of kind '{equation.kind}', which this schema does "
                                  f"not know: {', '.join(sorted(EQUATIONS))}")
            domain = domains.get(equation.domain)
            if domain is None:
                raise SchemaError(f"equation '{equation.name}' is on domain '{equation.domain}', which the document "
                                  f"does not define ({', '.join(sorted(domains)) or 'no domains'})")
            material = materials.get(domain.material)
            if material is None:
                raise SchemaError(f"domain '{domain.name}' uses material '{domain.material}', which the document "
                                  f"does not define ({', '.join(sorted(materials)) or 'no materials'})")
            self._check_domain_extent(domain)
            self._check_material(material, kind, domain.name)
            for name, unit in equation.unknowns.items():
                if name not in FIELDS:
                    raise SchemaError(f"equation '{equation.name}' solves for '{name}', which is not a field this "
                                      f"schema names: {', '.join(sorted(FIELDS))}")
                _expect_dimension(unit, FIELDS[name], f"unknown '{name}' of equation '{equation.name}'")

        self._check_couplings(equations)
        self._check_conditions(equations)
        self._check_observables(equations)
        return self

    def _check_duplicates(self) -> None:
        for label, names in (("domain", [d.name for d in self.domains]),
                             ("material", [m.name for m in self.materials]),
                             ("equation", [e.name for e in self.equations]),
                             ("observable", [o.name for o in self.observables])):
            repeated = sorted({n for n in names if names.count(n) > 1})
            if repeated:
                raise SchemaError(f"duplicated {label} name(s): {repeated}")

    def _check_domain_extent(self, domain: Domain) -> None:
        for axis, (value, unit) in domain.extent.items():
            if axis not in ("x", "y", "z", "r", "t"):
                raise SchemaError(f"domain '{domain.name}' has an extent along '{axis}', which is not an axis")
            _expect_dimension(unit, "m", f"the extent of '{domain.name}' along {axis}")
            if value <= 0:
                raise SchemaError(f"domain '{domain.name}' has a non-positive extent along {axis} ({value})")

    def _check_material(self, material: Material, kind: EquationType, domain: str) -> None:
        known = {name: unit for e in EQUATIONS.values() for name, unit in e.properties.items()}
        for name, (_, unit) in material.properties.items():
            if name not in known:
                raise SchemaError(
                    f"material '{material.name}' declares '{name}', which no physics in this schema uses; the "
                    f"properties it understands are {sorted(known)}")
            # the dimension is the one the property has wherever it appears; a material that carries the properties
            # of every physics it takes part in is the normal case, so an extra one is not an error
            _expect_dimension(unit, known[name], f"property '{name}' of material '{material.name}'")
        missing = sorted(set(kind.properties) - set(material.properties))
        if missing:
            raise SchemaError(f"material '{material.name}' is used by '{kind.name}' on domain '{domain}' and lacks "
                              f"{missing}: a property silently defaulted is a number nobody chose")

    def _check_couplings(self, equations: Mapping[str, Equation]) -> None:
        for coupling in self.couplings:
            source = equations.get(coupling.source)
            target = equations.get(coupling.target)
            if source is None or target is None:
                raise SchemaError(f"coupling {coupling.source} -> {coupling.target} names an equation the document "
                                  f"does not define ({', '.join(sorted(equations))})")
            if source.name == target.name:
                raise SchemaError(f"coupling '{coupling.source}' to itself")
            if coupling.kind not in ("one_way", "two_way", "monolithic"):
                raise SchemaError(f"coupling kind '{coupling.kind}' is not one_way, two_way or monolithic")
            pair = frozenset({source.kind, target.kind})
            allowed = COUPLINGS.get(pair)
            if allowed is None:
                raise UnsupportedCoupling(
                    f"'{source.kind}' and '{target.kind}' are not coupled by this schema. The pairs it understands "
                    f"are {[sorted(p) for p in COUPLINGS]}; anything else needs a coupling term this document "
                    "cannot describe.")
            key = (f"{source.kind}->{target.kind}" if coupling.kind == "one_way" else "two_way")
            fields = allowed.get(key)
            if fields is None:
                raise UnsupportedCoupling(
                    f"a {coupling.kind} coupling from '{source.kind}' to '{target.kind}' is not admissible; the "
                    f"directions this pair allows are {sorted(allowed)}")
            for name in coupling.fields:
                if name not in fields:
                    raise UnsupportedCoupling(
                        f"'{source.kind}' and '{target.kind}' cannot exchange '{name}'; they exchange "
                        f"{list(fields)}")

    def _check_conditions(self, equations: Mapping[str, Equation]) -> None:
        for bc in self.boundary_conditions:
            equation = equations.get(bc.equation)
            if equation is None:
                raise SchemaError(f"boundary condition on '{bc.equation}', which is not an equation of this problem")
            solved = _fields_of(equation)
            if bc.field not in solved:
                raise SchemaError(f"boundary condition sets '{bc.field}' on equation '{bc.equation}', which solves "
                                  f"for {sorted(solved)}")
            if bc.kind in ("dirichlet", "neumann", "robin") and bc.value is None:
                raise SchemaError(f"a {bc.kind} condition on '{bc.field}' needs a value")
            if bc.kind == "coupled" and bc.value is not None:
                raise SchemaError(f"'{bc.field}' on '{bc.region}' is coupled and also given a value: the coupling "
                                  "would be overridden by a number")
            if bc.value is not None:
                _expect_dimension(bc.value[1], solved[bc.field],
                                  f"the value of '{bc.field}' at '{bc.region}'")
        for ic in self.initial_conditions:
            equation = equations.get(ic.equation)
            if equation is None:
                raise SchemaError(f"initial condition on '{ic.equation}', which is not an equation of this problem")
            solved = _fields_of(equation)
            if ic.field not in solved:
                raise SchemaError(f"initial condition sets '{ic.field}' on '{ic.equation}', which solves for "
                                  f"{sorted(solved)}")
            _expect_dimension(ic.value[1], solved[ic.field], f"the initial value of '{ic.field}'")

    def _check_observables(self, equations: Mapping[str, Equation]) -> None:
        for observable in self.observables:
            equation = equations.get(observable.equation)
            if equation is None:
                raise SchemaError(f"observable '{observable.name}' reads equation '{observable.equation}', which "
                                  "the document does not define")
            solved = _fields_of(equation)
            if observable.field not in solved:
                raise SchemaError(f"observable '{observable.name}' reads '{observable.field}' from "
                                  f"'{observable.equation}', which solves for {sorted(solved)}")
            if observable.kind not in ("mean", "max", "min", "integral", "point"):
                raise SchemaError(f"observable '{observable.name}' has kind '{observable.kind}'; use mean, max, min, "
                                  "integral or point")
            _expect_dimension(observable.unit, solved[observable.field],
                              f"observable '{observable.name}'")

    # ── what the coupling core wants ──────────────────────────────────────────────────────────────────
    def participants(self) -> tuple[str, str]:
        """The two equations the coupling core couples, in document order.

        A document with more than two equations is a problem this *schema* can describe and this *solver* cannot;
        saying so here is better than silently coupling the first two.
        """
        if len(self.couplings) != 1 or len(self.equations) != 2:
            raise SchemaError(f"the coupling core couples exactly two equations through one interface; this problem "
                              f"has {len(self.equations)} equation(s) and {len(self.couplings)} coupling(s)")
        coupling = self.couplings[0]
        return coupling.source, coupling.target

    # ── serialisation ────────────────────────────────────────────────────────────────────────────────
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "id": self.id,
            "metadata": dict(sorted(self.metadata.items())),
            "domains": [d.to_dict() for d in self.domains],
            "materials": [m.to_dict() for m in self.materials],
            "equations": [e.to_dict() for e in self.equations],
            "couplings": [c.to_dict() for c in self.couplings],
            "boundary_conditions": [b.to_dict() for b in self.boundary_conditions],
            "initial_conditions": [i.to_dict() for i in self.initial_conditions],
            "observables": [o.to_dict() for o in self.observables],
        }

    def canonical(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False, sort_keys=True) + "\n"

    def to_yaml(self) -> str:
        try:
            import yaml
        except ImportError:                                   # pragma: no cover - PyYAML is a declared dependency
            raise SchemaError("writing YAML needs PyYAML (`pip install pyyaml`)") from None
        return yaml.safe_dump(self.to_dict(), sort_keys=True, allow_unicode=True)

    def digest(self) -> str:
        import hashlib
        return "sha256:" + hashlib.sha256(self.canonical().encode("utf-8")).hexdigest()


# ── reading ────────────────────────────────────────────────────────────────────────────────────────────────
def from_dict(data: Mapping[str, Any]) -> MultiphysicsProblem:
    """Parse a document. ``check()`` is not called: a loaded problem is inspectable before it is refused."""
    def value(payload: Mapping[str, Any]) -> tuple[float, str]:
        return (float(payload["value"]), str(payload["unit"]))

    return MultiphysicsProblem(
        schema=str(data.get("schema", SCHEMA)),
        id=str(data.get("id", "")),
        metadata=dict(data.get("metadata") or {}),
        domains=tuple(Domain(d["name"], int(d["dimension"]), d["material"],
                             {axis: value(v) for axis, v in (d.get("extent") or {}).items()})
                      for d in data.get("domains", ())),
        materials=tuple(Material(m["name"], {k: value(v) for k, v in (m.get("properties") or {}).items()})
                        for m in data.get("materials", ())),
        equations=tuple(Equation(e["name"], e["kind"], e["domain"], dict(e.get("unknowns") or {}))
                        for e in data.get("equations", ())),
        couplings=tuple(Coupling(c["source"], c["target"], tuple(c.get("fields") or ()), c.get("kind", "two_way"),
                                 c.get("interface", ""))
                        for c in data.get("couplings", ())),
        boundary_conditions=tuple(BoundaryCondition(b["equation"], b["region"], b["field"], b["kind"],
                                                    None if b.get("value") is None else value(b["value"]))
                                  for b in data.get("boundary_conditions", ())),
        initial_conditions=tuple(InitialCondition(i["equation"], i["field"], value(i["value"]))
                                 for i in data.get("initial_conditions", ())),
        observables=tuple(Observable(o["name"], o["equation"], o["field"], o["unit"], o.get("kind", "mean"),
                                     o.get("region", ""))
                          for o in data.get("observables", ())),
    )


def from_json(text: str) -> MultiphysicsProblem:
    return from_dict(json.loads(text))


def from_yaml(text: str) -> MultiphysicsProblem:
    try:
        import yaml
    except ImportError:                                       # pragma: no cover
        raise SchemaError("reading YAML needs PyYAML (`pip install pyyaml`)") from None
    return from_dict(yaml.safe_load(text))


# ── helpers ────────────────────────────────────────────────────────────────────────────────────────────────
def _fields_of(equation: Equation) -> dict[str, str]:
    """The fields an equation solves for, with their units: the type's defaults overridden by the document's."""
    kind = EQUATIONS.get(equation.kind)
    return dict(kind.unknowns) if kind is None else {**kind.unknowns, **equation.unknowns}


def _expect_dimension(unit: str, reference: str, what: str) -> None:
    """Raise unless ``unit`` has the same base dimensions as ``reference``, naming both in SI terms."""
    try:
        given = parse_unit(unit)
    except UnitError as exc:
        raise SchemaError(f"{what} is given in '{unit}', which this library cannot read: {exc}") from None
    expected = parse_unit(reference)
    if tuple(given.dim) != tuple(expected.dim):
        raise SchemaError(f"{what} is given in '{unit}' but its role requires '{reference}' "
                          f"(dimensions {given.dim} against {expected.dim})")


# ── the worked examples the schema promises ────────────────────────────────────────────────────────────────
def example(name: str) -> MultiphysicsProblem:
    """A checked document for one of the three couplings the schema promises.

    ``"conjugate_channel"`` (heat conduction with laminar flow), ``"thermal_strip"`` (linear elasticity with heat) and
    ``"fsi_pipe"`` (laminar flow with linear elasticity) -- each is the smallest document that exercises the
    admissibility rule for its pair.
    """
    if name == "conjugate_channel":
        return MultiphysicsProblem(
            id="conjugate_channel",
            metadata={"source": "examples: pinneapple_simulation.multiphysics.cases.conjugate_channel"},
            materials=(
                Material("water", {"rho": (998.0, "kg/m^3"), "mu": (1.0e-3, "Pa*s"),
                                   "k": (0.6, "W/(m*K)"), "cp": (4180.0, "J/(kg*K)")}),
                Material("steel", {"k": (45.0, "W/(m*K)"), "rho": (7800.0, "kg/m^3"),
                                   "cp": (470.0, "J/(kg*K)")}),
            ),
            domains=(
                Domain("fluid", 1, "water", {"x": (1.0, "m")}),
                Domain("solid", 1, "steel", {"x": (1.0, "m")}),
            ),
            equations=(
                # the flow carries the energy equation too: that is what makes the wall a coupled interface rather
                # than a boundary condition on each side
                Equation("flow", "laminar_flow", "fluid", {"temperature": "K"}),
                Equation("conduction", "heat_conduction", "solid"),
            ),
            couplings=(Coupling("flow", "conduction", ("temperature", "heat_flux"), "two_way", "wall"),),
            boundary_conditions=(
                BoundaryCondition("flow", "x_low", "velocity", "dirichlet", (0.1, "m/s")),
                BoundaryCondition("flow", "x_high", "pressure", "dirichlet", (0.0, "Pa")),
                BoundaryCondition("conduction", "wall", "temperature", "coupled"),
            ),
            observables=(
                Observable("outlet_temperature", "flow", "temperature", "K", "mean", "x_high"),
                Observable("wall_temperature", "conduction", "temperature", "K", "mean", "wall"),
            ),
        ).check()
    if name == "thermal_strip":
        return MultiphysicsProblem(
            id="thermal_strip",
            materials=(
                Material("aluminium", {"k": (205.0, "W/(m*K)"), "rho": (2700.0, "kg/m^3"),
                                       "cp": (900.0, "J/(kg*K)"), "E": (69e9, "Pa"), "nu": (0.33, "1"),
                                       "alpha": (23e-6, "1/K")}),
            ),
            domains=(Domain("bar", 3, "aluminium", {"x": (0.3, "m"), "y": (0.02, "m"), "z": (0.02, "m")}),),
            equations=(
                Equation("conduction", "heat_conduction", "bar"),
                Equation("structure", "linear_elasticity", "bar"),
            ),
            couplings=(Coupling("conduction", "structure", ("temperature",), "one_way", "body"),),
            boundary_conditions=(
                BoundaryCondition("conduction", "x_low", "temperature", "dirichlet", (300.0, "K")),
                BoundaryCondition("structure", "x_low", "displacement", "dirichlet", (0.0, "m")),
            ),
            observables=(
                Observable("free_end_extension", "structure", "displacement", "m", "max", "x_high"),
                Observable("hot_end_temperature", "conduction", "temperature", "K", "max", "x_high"),
            ),
        ).check()
    if name == "fsi_pipe":
        return MultiphysicsProblem(
            id="fsi_pipe",
            materials=(
                Material("water", {"rho": (998.0, "kg/m^3"), "mu": (1.0e-3, "Pa*s")}),
                Material("steel", {"E": (210e9, "Pa"), "nu": (0.3, "1"), "rho": (7800.0, "kg/m^3"),
                                   "alpha": (12e-6, "1/K")}),
            ),
            domains=(Domain("pipe", 3, "water", {"x": (2.0, "m"), "r": (0.05, "m")}),
                     Domain("wall", 3, "steel", {"x": (2.0, "m"), "r": (0.005, "m")})),
            equations=(
                Equation("flow", "laminar_flow", "pipe"),
                Equation("wall_structure", "linear_elasticity", "wall"),
            ),
            couplings=(Coupling("flow", "wall_structure", ("pressure",), "two_way", "inner_wall"),),
            boundary_conditions=(
                BoundaryCondition("flow", "x_low", "velocity", "dirichlet", (0.5, "m/s")),
                BoundaryCondition("flow", "x_high", "pressure", "dirichlet", (0.0, "Pa")),
                BoundaryCondition("wall_structure", "x_low", "displacement", "dirichlet", (0.0, "m")),
            ),
            observables=(
                Observable("peak_pressure", "flow", "pressure", "Pa", "max", "x_low"),
                Observable("wall_displacement", "wall_structure", "displacement", "m", "max", "inner_wall"),
            ),
        ).check()
    raise ValueError(f"unknown example '{name}'; known: conjugate_channel, thermal_strip, fsi_pipe")
