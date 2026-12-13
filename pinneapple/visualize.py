"""``pp.visualize``: fields, their comparison and their animation, from one entry point.

The renderers are ``pinneapple_tools.visualization``; this module binds the ones a result needs --
comparing two fields on the same axes, comparing two solutions, animating a scalar field over time --
and ``can_render``, which answers whether this installation has what a given render needs before it is
attempted. ``pp.viz.field_view`` remains the higher-level door for a mesh and its fields; this one is
the layer beneath it.
"""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # the names are resolved lazily below; this is what they are
    from pinneapple_tools.visualization import (
        SolutionComparison,
        animate_scalar_field,
        can_render,
        compare_fields,
        compare_solutions,
    )
__all__ = ["compare_fields", "compare_solutions", "animate_scalar_field", "can_render", "SolutionComparison"]

_EXPORTS = {
    "compare_fields": ("pinneapple_tools.visualization", "compare_fields"),
    "compare_solutions": ("pinneapple_tools.visualization", "compare_solutions"),
    "animate_scalar_field": ("pinneapple_tools.visualization", "animate_scalar_field"),
    "can_render": ("pinneapple_tools.visualization", "can_render"),
    "SolutionComparison": ("pinneapple_tools.visualization", "SolutionComparison"),
}


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attribute = _EXPORTS[name]
        value = getattr(importlib.import_module(module_name), attribute)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'pinneapple.visualize' has no attribute '{name}'")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
