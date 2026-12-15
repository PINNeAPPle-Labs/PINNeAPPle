"""Everything ``pp`` reaches that the front door does not advertise.

``import pinneapple as pp`` answers a short list of names -- the ones a tutorial types, in
``pp.__all__``. The rest of the platform is still one attribute away; it just lives here, out of
the doorway, so nobody has to weigh ninety-nine submodules against the ten that matter::

    pp.advanced.cfd          the same module as pp.cfd
    pp.advanced.veriphysics  the same module as pp.veriphysics
    pp.advanced.uq           ...

This is a second way in, not a move: every name here resolves through the same table the top-level
package uses, so ``pp.cfd`` and ``pp.advanced.cfd`` are one object, not two copies. Nothing was
removed from ``pp``, and nothing needs to be: the list that shrank is the one that answers
``from pinneapple import *`` and ``dir(pp)``. Explicit legacy imports and attribute
access remain supported.

See docs/architecture/public_namespace.md for the map and the reason.
"""
from __future__ import annotations

__all__ = ["namespaces", "attributes"]


def _parent():
    import pinneapple

    return pinneapple


def namespaces() -> list[str]:
    """The submodule aliases reachable from here, sorted (``pp.advanced.cfd``, ...)."""
    return sorted(_parent()._SUBMODULES)


def attributes() -> list[str]:
    """The eager and lazy objects reachable from here, sorted."""
    package = _parent()
    return sorted(set(package._LAZY_ATTRS) | package._EAGER_ATTRS)


def __getattr__(name: str):
    package = _parent()
    if name in package._SUBMODULES or name in package._LAZY_ATTRS or name in package._EAGER_ATTRS:
        return getattr(package, name)
    raise AttributeError(
        f"pinneapple.advanced has no {name!r}. The namespaces it forwards are {namespaces()}; "
        "the front door is pinneapple.__all__."
    )


def __dir__() -> list[str]:
    return sorted(set(__all__) | set(namespaces()) | set(attributes()))
