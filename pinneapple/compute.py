"""``pp.compute``: which backend a calculation runs on, chosen explicitly and never silently.

``pinneapple_tools.compute_backends`` provides PyTorch, JAX and Warp behind one interface, with
``get_backend``/``set_backend``. The rule the library keeps is that a backend that is not installed is
*declared*, not downgraded: a calculation that asked for JAX and got NumPy is a different calculation.
"""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # the names are resolved lazily below; this is what they are
    from pinneapple_tools.compute_backends import Backend, JAXBackend, get_backend, set_backend
__all__ = ["get_backend", "set_backend", "Backend", "JAXBackend"]

_EXPORTS = {
    "get_backend": ("pinneapple_tools.compute_backends", "get_backend"),
    "set_backend": ("pinneapple_tools.compute_backends", "set_backend"),
    "Backend": ("pinneapple_tools.compute_backends", "Backend"),
    "JAXBackend": ("pinneapple_tools.compute_backends", "JAXBackend"),
}


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attribute = _EXPORTS[name]
        value = getattr(importlib.import_module(module_name), attribute)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'pinneapple.compute' has no attribute '{name}'")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
