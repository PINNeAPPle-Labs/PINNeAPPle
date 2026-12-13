"""``pp.problem``: the declarative specification of a physical case, in one vocabulary.

``pp.PhysicalProblem`` is how a problem is *posed to a solver*; this module is how a case is
*described to anyone* — including a reader, a report and the VeriPhysics gates. The distinction is
the one #204 recorded: the same concept was written three times in three formats (a tuple of field
names in the problem spec, a ``Field`` with a unit in the dataset manifest, a name/unit dictionary
in a model card) and three definitions diverge. ``pinneapple_core.ontology`` is the single
definition, and this module is its door.

Every model here uses ``extra="forbid"``: a misspelled key is an error, not a silently ignored
field. A physical quantity carries its unit — a ``Field`` and a ``Parameter`` have one, and a
``Material`` is refused outright when a property has no unit in its ``units`` map ("a property
without a unit is a number whose meaning is a guess").

``PhysicalSystem`` checks the cross-references at construction, so a field naming an axis the
domain does not declare is refused there and not three stages later.

    from pinneapple.problem import Axis, Domain, Field, Material, PhysicalSystem

    case = PhysicalSystem(
        name="plate, forced convection",
        domain=Domain(axes=[Axis(name="x", unit="m", bounds=(0.0, 1.0))]),
        fields=[Field(name="T", unit="K", axes=["x"], role="solution")],
        materials=[Material(name="steel", properties={"k": 45.0}, units={"k": "W/(m*K)"})],
    )

A **before-execution** check that refuses an incomplete or inconsistent specification is the other
half of this phase and is not built yet: today the ontology refuses a malformed *record*, not a
case that is well-formed and unsolvable (no boundary condition, an unconstrained field). That gap
is tracked in ``docs/program/status.json`` (phase 05) and is deliberately not papered over here.

The word "domain" appears in this module as the axes-with-units record of a system. The region you
mesh is ``pp.domain.Domain``; the two are different objects on purpose, and mixing them up is the
error this namespace exists to prevent.
"""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # the names are resolved lazily below; this is what they are
    from pinneapple_core.ontology import (
        Axis,
        BoundaryCondition,
        ConstitutiveLaw,
        Domain,
        Field,
        Geometry,
        GoverningEquation,
        InitialCondition,
        Material,
        Observation,
        Parameter,
        PhysicalSystem,
        Solver,
    )

__all__ = [
    "Axis",
    "Domain",
    "Geometry",
    "Field",
    "Parameter",
    "Material",
    "ConstitutiveLaw",
    "GoverningEquation",
    "BoundaryCondition",
    "InitialCondition",
    "Observation",
    "Solver",
    "PhysicalSystem",
]

_EXPORTS = {name: ("pinneapple_core.ontology", name) for name in __all__}


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr = _EXPORTS[name]
        value = getattr(importlib.import_module(module_name), attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'pinneapple.problem' has no attribute '{name}'")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
