"""Registry mapping problem preset names to factory functions.

Usage
-----
from pinneapple_physics.pde_environment.presets.registry import get_preset, list_presets

spec = get_preset("burgers_1d", nu=0.02)
spec = get_preset("ns_incompressible_2d", Re=200.0)
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

from ..spec import ProblemSpec

_REGISTRY: dict[str, Callable[..., ProblemSpec]] = {}


def register_preset(name: str):
    """Decorator to register a preset factory function by name."""
    def deco(fn: Callable[..., ProblemSpec]) -> Callable[..., ProblemSpec]:
        key = str(name).lower().strip()
        _REGISTRY[key] = fn
        return fn
    return deco


def get_preset(name: str, **kwargs: Any) -> ProblemSpec:
    """Instantiate a problem preset by name.

    Parameters
    ----------
    name : preset identifier (case-insensitive)
    **kwargs : passed to the preset factory (e.g. nu=0.01, Re=200)

    Raises
    ------
    KeyError if the name is not registered.
    """
    key = str(name).lower().strip()
    if key not in _REGISTRY:
        _auto_register()
    if key not in _REGISTRY:
        raise KeyError(
            f"Unknown problem preset '{name}'. Available: {list_presets()}"
        )
    spec = _REGISTRY[key](**kwargs)
    # The factory knows its own name; the registry knows the key it was asked for. Keep both, so a
    # solver downstream can find the preset's fixtures and a report can name the case a user ran.
    # ProblemSpec is frozen, so this is a copy with the identity filled in, not a mutation.
    changes = {}
    if not getattr(spec, "problem_id", ""):
        changes["problem_id"] = key
    if "preset" not in (getattr(spec, "meta", {}) or {}):
        changes["meta"] = {**(spec.meta or {}), "preset": key}
    return replace(spec, **changes) if changes else spec


def list_presets() -> list[str]:
    """Return sorted list of all registered preset names."""
    _auto_register()
    return sorted(_REGISTRY.keys())


def _auto_register() -> None:
    """Import preset modules so their decorators execute."""
    from . import academics as _ac  # noqa: F401
    from . import cfd as _cfd  # noqa: F401
    try:
        from . import industry as _ind  # noqa: F401
    except Exception:
        pass
    try:
        from . import structural as _struct  # noqa: F401
    except Exception:
        pass
    try:
        from . import engineering as _eng  # noqa: F401
    except Exception:
        pass
    try:
        from . import multidisciplinary as _multi  # noqa: F401
    except Exception:
        pass
    try:
        from . import solid_mechanics as _sm  # noqa: F401
    except Exception:
        pass
    try:
        from . import terramechanics as _terra  # noqa: F401
    except Exception:
        pass
    try:
        from . import turbomachinery as _turbo  # noqa: F401
    except Exception:
        pass
    try:
        from . import astrophysics as _astro  # noqa: F401
    except Exception:
        pass
    try:
        from . import electromagnetics as _em  # noqa: F401
    except Exception:
        pass
    try:
        from . import integral as _integral  # noqa: F401
    except Exception:
        pass
