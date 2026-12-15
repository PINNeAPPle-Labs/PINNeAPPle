"""``pp.components``: the engineering parts a system is assembled from.

``pinneapple_systems.process_components`` carries the 1-D process library -- a pipe, a heat exchanger,
a valve, a polytropic path, a compressor map -- each with its specification, its result and its
envelope (``OutOfEnvelopeError`` is raised rather than extrapolating silently). A component is a
specification plus a solve, which is what lets one be validated on its own before it is placed in a
system.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # the names are resolved lazily below; this is what they are
    from pinneapple_systems.process_components import (
        GasState,
        HeatExchangerSpec,
        OutOfEnvelopeError,
        PipeSpec,
        PressureProfile,
    )
    from pinneapple_systems.process_components.catalog import (
        CATALOG,
        ComponentEvidence,
        EngineeringComponent,
        Geometry,
    )
__all__ = [
    "PipeSpec",
    "HeatExchangerSpec",
    "PressureProfile",
    "GasState",
    "OutOfEnvelopeError",
    "EngineeringComponent",
    "Geometry",
    "ComponentEvidence",
    "CATALOG",
]

_EXPORTS = {
    "PipeSpec": ("pinneapple_systems.process_components", "PipeSpec"),
    "HeatExchangerSpec": ("pinneapple_systems.process_components", "HeatExchangerSpec"),
    "PressureProfile": ("pinneapple_systems.process_components", "PressureProfile"),
    "GasState": ("pinneapple_systems.process_components", "GasState"),
    "OutOfEnvelopeError": ("pinneapple_systems.process_components", "OutOfEnvelopeError"),
    # the bundle: geometry, parameters, equations, ports and compatible solvers on one object
    "EngineeringComponent": (
        "pinneapple_systems.process_components.catalog",
        "EngineeringComponent",
    ),
    "Geometry": ("pinneapple_systems.process_components.catalog", "Geometry"),
    "ComponentEvidence": ("pinneapple_systems.process_components.catalog", "ComponentEvidence"),
    "CATALOG": ("pinneapple_systems.process_components.catalog", "CATALOG"),
}


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attribute = _EXPORTS[name]
        value = getattr(importlib.import_module(module_name), attribute)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'pinneapple.components' has no attribute '{name}'")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
