"""``pp.materials``: a material with units, and the refusal to take one without.

The ontology's ``Material`` refuses a property that has no unit in its ``units`` map -- "a property
without a unit is a number whose meaning is a guess". That refusal is the reason this namespace is
worth having: the alternative, a table of floats whose units live in a comment, is what the library
had in more than one place.

The library itself is ``pinneapple_data.materials``: three metals and water, every property a
``Sourced`` -- a value in SI, the unit, the handbook it was read from and the range over which the
reference states it -- with ``get(name)[property]`` refusing a property nobody sourced. It is small on
purpose: what it replaces is a handful of closed-form modules each carrying its own table
(``docs/program/DUPLICATION.md`` #4), not a material database.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # the names are resolved lazily below; this is what they are
    from pinneapple_core.ontology import ConstitutiveLaw, Material, Parameter
    from pinneapple_data.materials import (
        LIBRARY,
        MaterialRecord,
        Sourced,
        UnsourcedProperty,
        get,
        list_materials,
    )
__all__ = [
    "Material",
    "Parameter",
    "ConstitutiveLaw",
    "LIBRARY",
    "MaterialRecord",
    "Sourced",
    "UnsourcedProperty",
    "get",
    "list_materials",
]

_EXPORTS = {
    "Material": ("pinneapple_core.ontology", "Material"),
    "Parameter": ("pinneapple_core.ontology", "Parameter"),
    "ConstitutiveLaw": ("pinneapple_core.ontology", "ConstitutiveLaw"),
    # the sourced library: value, unit, reference and validity range per property
    "LIBRARY": ("pinneapple_data.materials", "LIBRARY"),
    "MaterialRecord": ("pinneapple_data.materials", "MaterialRecord"),
    "Sourced": ("pinneapple_data.materials", "Sourced"),
    "UnsourcedProperty": ("pinneapple_data.materials", "UnsourcedProperty"),
    "get": ("pinneapple_data.materials", "get"),
    "list_materials": ("pinneapple_data.materials", "list_materials"),
}


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attribute = _EXPORTS[name]
        value = getattr(importlib.import_module(module_name), attribute)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'pinneapple.materials' has no attribute '{name}'")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
