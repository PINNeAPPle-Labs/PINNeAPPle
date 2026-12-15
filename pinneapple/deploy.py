"""``pp.deploy``: a validated model out of the library and into something that serves it.

Two halves, and they are not the same step:

**Export.** ``pinneapple_tools.model_export`` writes ONNX and TorchScript. A deployment that skips the validation
gates is a deployment of an unvalidated model; ``pp.validate`` is the step before this one, and it is not optional.

**The boundary.** ``pinneapple_tools.serving`` is the request side: an :class:`InputSchema` of fields with units
and ranges, then the applicability envelope the model was fitted with, then one of four outcomes -- answered,
fallback to the physical solver, abstained, or rejected before the model was reached. It wraps
``GuardedPredictor`` rather than re-deciding anything the envelope already decides.

What this module still does not claim is a serving stack: the HTTP layer lives in the engineering API, not here.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # the names are resolved lazily below; this is what they are
    from pinneapple_tools.model_export import export_onnx, export_torchscript
    from pinneapple_tools.serving import OUTCOMES, Answer, Field, InputSchema, ServingBoundary
__all__ = [
    "export_onnx",
    "export_torchscript",
    "Field",
    "InputSchema",
    "ServingBoundary",
    "Answer",
    "OUTCOMES",
]

_EXPORTS = {
    "export_onnx": ("pinneapple_tools.model_export", "export_onnx"),
    "export_torchscript": ("pinneapple_tools.model_export", "export_torchscript"),
    "Field": ("pinneapple_tools.serving", "Field"),
    "InputSchema": ("pinneapple_tools.serving", "InputSchema"),
    "ServingBoundary": ("pinneapple_tools.serving", "ServingBoundary"),
    "Answer": ("pinneapple_tools.serving", "Answer"),
    "OUTCOMES": ("pinneapple_tools.serving", "OUTCOMES"),
}


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attribute = _EXPORTS[name]
        value = getattr(importlib.import_module(module_name), attribute)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'pinneapple.deploy' has no attribute '{name}'")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
