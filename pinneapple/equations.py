"""``pp.equations``: an equation written as text, parsed safely, and turned into residuals.

``pinneapple_physics.symbolic_pde`` compiles a symbolic PDE into residuals and boundary conditions.
The parsing is deliberately not ``eval``: an equation from a user, a file or a model is untrusted
input, and the parser accepts a restricted grammar rather than executing Python.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # the names are resolved lazily below; this is what they are
    from pinneapple_physics.symbolic_pde import (
        DirichletBC,
        HardBC,
        NeumannBC,
        PeriodicBC,
        SymbolicPDE,
        auto_residual,
        pde_from_sympy,
    )
__all__ = [
    "SymbolicPDE",
    "HardBC",
    "PeriodicBC",
    "NeumannBC",
    "DirichletBC",
    "pde_from_sympy",
    "auto_residual",
]

_EXPORTS = {
    "SymbolicPDE": ("pinneapple_physics.symbolic_pde", "SymbolicPDE"),
    "HardBC": ("pinneapple_physics.symbolic_pde", "HardBC"),
    "PeriodicBC": ("pinneapple_physics.symbolic_pde", "PeriodicBC"),
    "NeumannBC": ("pinneapple_physics.symbolic_pde", "NeumannBC"),
    "DirichletBC": ("pinneapple_physics.symbolic_pde", "DirichletBC"),
    "pde_from_sympy": ("pinneapple_physics.symbolic_pde", "pde_from_sympy"),
    "auto_residual": ("pinneapple_physics.symbolic_pde", "auto_residual"),
}


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attribute = _EXPORTS[name]
        value = getattr(importlib.import_module(module_name), attribute)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'pinneapple.equations' has no attribute '{name}'")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
