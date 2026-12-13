"""``pp.domain``: the region a problem is posed on, as one object.

A domain is what a mesher meshes, a sampler samples and a solver integrates over. Until this
module existed, that object was ``pinneapple_core.domain.Domain``, reachable only through
``pp.core`` — which is the shared-primitives package, not a place a user of the high-level API
would think to look. This is the door, not a second implementation: everything here *is* the
object in ``pinneapple_core``, so ``isinstance`` across the two is true.

What lives here is the **computational** region. The word "domain" also names a declarative
concept — the axes of a system with their units — and that one is a different object on purpose:
it is part of a problem's specification and lives in :mod:`pinneapple.problem`
(``pinneapple_core.ontology.Domain``). Keeping them apart is the point of the ontology (#204): a
region you can mesh is not a list of axes with units, and code that conflates them ends up
guessing which one it was given.

    import pinneapple as pp

    region = pp.domain.Domain([0, 0], [1, 1])          # the unit square
    region.contains([0.5, 0.5])                        # True
    region.volume()                                    # 1.0
    points = region.sample_interior(1_000, seed=0)     # collocation points, reproducible

For a region with named boundary parts — the tags a boundary condition is attached to — use
:class:`pp.geometry.Geometry`, which is a ``Domain`` plus that map.
"""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # the names are resolved lazily below; this is what they are
    from pinneapple_core.domain import Domain

__all__ = ["Domain"]

#: name -> (module, attribute). Lazy, so ``import pinneapple`` stays cheap and a missing optional
#: dependency in one namespace cannot break the others.
_EXPORTS = {
    "Domain": ("pinneapple_core.domain", "Domain"),
}


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr = _EXPORTS[name]
        value = getattr(importlib.import_module(module_name), attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'pinneapple.domain' has no attribute '{name}'")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
