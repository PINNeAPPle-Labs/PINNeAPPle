"""``pp.multiphysics``: two physics, one interface, and the check that the interface conserves.

``pinneapple_simulation.multiphysics`` declares the couplings and the cases; the co-simulation engine
that drives them is ``pinneapple_systems.cosimulation``. The namespace exists because the failure mode
of a coupled run is not a wrong number in either physics -- it is a flux that does not balance at the
interface, which neither solver can see on its own.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # the names are resolved lazily below; this is what they are
    from pinneapple_simulation.multiphysics import (
        CASES,
        COUPLINGS,
        Component,
        CoupledCase,
        Coupling,
        Port,
        System,
    )
__all__ = ["Coupling", "CoupledCase", "COUPLINGS", "CASES", "Port", "Component", "System"]

_EXPORTS = {
    "Coupling": ("pinneapple_simulation.multiphysics", "Coupling"),
    "CoupledCase": ("pinneapple_simulation.multiphysics", "CoupledCase"),
    "COUPLINGS": ("pinneapple_simulation.multiphysics", "COUPLINGS"),
    "CASES": ("pinneapple_simulation.multiphysics", "CASES"),
    "Port": ("pinneapple_simulation.multiphysics", "Port"),
    "Component": ("pinneapple_simulation.multiphysics", "Component"),
    "System": ("pinneapple_simulation.multiphysics", "System"),
}


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attribute = _EXPORTS[name]
        value = getattr(importlib.import_module(module_name), attribute)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'pinneapple.multiphysics' has no attribute '{name}'")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
