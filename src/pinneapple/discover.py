"""``pp.discover``: the equation behind the data, and how sure the answer is.

``pinneapple_analysis.inverse_problems`` holds the machinery -- a candidate library, ensemble Kalman
inversion, symbolic distillation, a Gaussian-process symbolic fit, missing-term detection. The point of
the namespace is that discovery is an *inverse problem* and is treated as one: a discovered equation
without its identifiability and its residual is a curve fit with a story attached.

``sindy`` and ``pde_find`` are here by name because that is what they are asked for by: sparse regression over a
library of candidates, with a held-out measurement of whether the equation predicts data it never saw, and a
dimensional check of whether the terms that survived can possibly be added together.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # the names are resolved lazily below; this is what they are
    from pinneapple_analysis.inverse_problems import (
        AmbiguityResult,
        CandidateLibrary,
        DistillationConfig,
        EnsembleKalmanInversion,
        EquationReport,
    )
    from pinneapple_analysis.inverse_problems.discovery import (
        DiscoveredEquation,
        Term,
        pde_find,
        sindy,
    )
__all__ = [
    "EnsembleKalmanInversion",
    "CandidateLibrary",
    "DistillationConfig",
    "EquationReport",
    "AmbiguityResult",
    "Term",
    "DiscoveredEquation",
    "sindy",
    "pde_find",
]

_EXPORTS = {
    "EnsembleKalmanInversion": ("pinneapple_analysis.inverse_problems", "EnsembleKalmanInversion"),
    "CandidateLibrary": ("pinneapple_analysis.inverse_problems", "CandidateLibrary"),
    "DistillationConfig": ("pinneapple_analysis.inverse_problems", "DistillationConfig"),
    "EquationReport": ("pinneapple_analysis.inverse_problems", "EquationReport"),
    "AmbiguityResult": ("pinneapple_analysis.inverse_problems", "AmbiguityResult"),
    # SINDy and PDE-FIND by name: sparse discovery with a held-out measurement and a dimensional check
    "Term": ("pinneapple_analysis.inverse_problems.discovery", "Term"),
    "DiscoveredEquation": ("pinneapple_analysis.inverse_problems.discovery", "DiscoveredEquation"),
    "sindy": ("pinneapple_analysis.inverse_problems.discovery", "sindy"),
    "pde_find": ("pinneapple_analysis.inverse_problems.discovery", "pde_find"),
}


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attribute = _EXPORTS[name]
        value = getattr(importlib.import_module(module_name), attribute)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'pinneapple.discover' has no attribute '{name}'")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
