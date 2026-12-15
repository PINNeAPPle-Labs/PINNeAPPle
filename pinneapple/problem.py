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

A **before-execution** check is here too. ``pp.problem.check(spec)`` returns every reason a case is
not solvable as written, and ``pp.problem.require_consistent(spec)`` raises unless there is none:
a field the PDE solves for with no condition, a condition attached to a field that does not exist,
an initial condition with no time axis, a domain bound on an axis that is not a coordinate, an
interface that does not name exactly two fields. It refuses the contradictions and only *flags* the
suspicious — a coupled system legitimately closes a variable without a condition per unknown, and
`ProblemSpec` has no way to say "this field is derived", so those are warnings and never block.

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
    from pinneapple_physics.pde_environment.consistency import (
        Finding,
        InconsistentProblem,
        check,
        require_consistent,
    )
    from pinneapple_physics.pde_environment.identifiability import (
        Identifiability,
        UnderDetermined,
        analyse,
        require_identifiable,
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
    # the pre-flight check: is this case solvable as written?
    "check",
    "require_consistent",
    "Finding",
    "InconsistentProblem",
    # and the second pre-flight pass: does anything actually determine each field?
    "analyse",
    "require_identifiable",
    "Identifiability",
    "UnderDetermined",
]

_EXPORTS = {name: ("pinneapple_core.ontology", name) for name in __all__[:13]}
_EXPORTS.update(
    {
        "check": ("pinneapple_physics.pde_environment.consistency", "check"),
        "require_consistent": (
            "pinneapple_physics.pde_environment.consistency",
            "require_consistent",
        ),
        "Finding": ("pinneapple_physics.pde_environment.consistency", "Finding"),
        "InconsistentProblem": (
            "pinneapple_physics.pde_environment.consistency",
            "InconsistentProblem",
        ),
        "Identifiability": (
            "pinneapple_physics.pde_environment.identifiability",
            "Identifiability",
        ),
        "UnderDetermined": (
            "pinneapple_physics.pde_environment.identifiability",
            "UnderDetermined",
        ),
        "analyse": ("pinneapple_physics.pde_environment.identifiability", "analyse"),
        "require_identifiable": (
            "pinneapple_physics.pde_environment.identifiability",
            "require_identifiable",
        ),
    }
)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr = _EXPORTS[name]
        value = getattr(importlib.import_module(module_name), attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'pinneapple.problem' has no attribute '{name}'")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
