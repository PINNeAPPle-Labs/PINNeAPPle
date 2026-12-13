"""``pp.materials``: a material with units, and the refusal to take one without.

The ontology's ``Material`` refuses a property that has no unit in its ``units`` map -- "a property
without a unit is a number whose meaning is a guess". That refusal is the reason this namespace is
worth having: the alternative, a table of floats whose units live in a comment, is what the library
had in more than one place.

What is *not* here yet is a materials library with sources and validity ranges; the closed-form
modules carry their own small tables, and ``docs/program/DUPLICATION.md`` records that as an open
duplication rather than a design.
"""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # the names are resolved lazily below; this is what they are
    from pinneapple_core.ontology import ConstitutiveLaw, Material, Parameter
__all__ = ["Material", "Parameter", "ConstitutiveLaw"]

_EXPORTS = {
    "Material": ("pinneapple_core.ontology", "Material"),
    "Parameter": ("pinneapple_core.ontology", "Parameter"),
    "ConstitutiveLaw": ("pinneapple_core.ontology", "ConstitutiveLaw"),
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
