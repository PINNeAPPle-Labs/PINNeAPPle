"""``pp.visualize``: fields, their comparison and their animation, from one entry point.

The renderers are ``pinneapple_tools.visualization``; this module binds the ones a result needs --
comparing two fields on the same axes, comparing two solutions, animating a scalar field over time --
and ``can_render``, which answers whether this installation has what a given render needs before it is
attempted. ``pp.viz.field_view`` remains the higher-level door for a mesh and its fields; this one is
the layer beneath it.

Two additions make it the whole loop rather than only the drawing: ``render_field`` is the one entry point
for a field -- scalar, vector or tensor, 1-D to 3-D, one instant or a trajectory -- and it writes the
picture and the VTU of the same numbers. ``verify`` and ``verify_in_browser`` read the artifact back and
say whether it holds the data: a blank PNG, a zero-extent GLB, a one-frame MP4 and a VTU whose arrays are
not the ones written all open, and all are reported as failures instead of as pictures of a result.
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
        render_field,
        write_vtu,
    )
    from pinneapple_tools.visualization.artifacts import ArtifactCheck, verify, verify_in_browser
__all__ = [
    "compare_fields",
    "compare_solutions",
    "animate_scalar_field",
    "can_render",
    "SolutionComparison",
    "render_field",
    "write_vtu",
    "verify",
    "verify_in_browser",
    "ArtifactCheck",
]

_EXPORTS = {
    "compare_fields": ("pinneapple_tools.visualization", "compare_fields"),
    "compare_solutions": ("pinneapple_tools.visualization", "compare_solutions"),
    "animate_scalar_field": ("pinneapple_tools.visualization", "animate_scalar_field"),
    "can_render": ("pinneapple_tools.visualization", "can_render"),
    "SolutionComparison": ("pinneapple_tools.visualization", "SolutionComparison"),
    "render_field": ("pinneapple_tools.visualization.fields", "render_field"),
    "write_vtu": ("pinneapple_tools.visualization.fields", "write_vtu"),
    "verify": ("pinneapple_tools.visualization.artifacts", "verify"),
    "verify_in_browser": ("pinneapple_tools.visualization.artifacts", "verify_in_browser"),
    "ArtifactCheck": ("pinneapple_tools.visualization.artifacts", "ArtifactCheck"),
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
