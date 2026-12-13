"""``pp.deploy``: a validated model out of the library and into something that serves it.

``pinneapple_tools.model_export`` writes ONNX and TorchScript. What this module deliberately does not
claim is a serving stack: the REST layer lives in the engineering API, not here, and a deployment that
skips the validation gates is a deployment of an unvalidated model. ``pp.validate`` is the step before
this one, and it is not optional.
"""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # the names are resolved lazily below; this is what they are
    from pinneapple_tools.model_export import export_onnx, export_torchscript
__all__ = ["export_onnx", "export_torchscript"]

_EXPORTS = {
    "export_onnx": ("pinneapple_tools.model_export", "export_onnx"),
    "export_torchscript": ("pinneapple_tools.model_export", "export_torchscript"),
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
