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

Two more things a region needs before it can be solved on, and both are here because they are declared
*about* a region rather than being one:

:class:`CoordinateSystem`
    how a point in the region is named. The same pipe is a box in cylindrical coordinates and an annulus
    in Cartesian ones, and the operators change with the frame even when the region does not — which is why
    the scale factors are a function of the point and not a constant.
:class:`Interface`
    the surface between two subdomains, with the fields exchanged across it and the condition that closes
    them. An interface that names the same subdomain twice, or exchanges no field, is a no-op that looks
    like a coupling; both are refused.

    pipe = pp.domain.CoordinateSystem.cylindrical(name="pipe")
    pipe.scale_factors([2.0, 0.0, 0.0])                # (1, 2, 1) at r = 2

    pp.domain.Interface("fluid", "solid", fields=("T",), kind="flux",
                        tags={"fluid": "wall", "solid": "hot"})
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # the names are resolved lazily below; this is what they are
    from pinneapple_core.coordinate_systems import CoordinateSystem
    from pinneapple_core.domain import Domain
    from pinneapple_core.interfaces import Interface

__all__ = ["CoordinateSystem", "Domain", "Interface", "check"]

if TYPE_CHECKING:  # resolved lazily below; this is what the names are
    from pinneapple_core.interfaces import check

#: name -> (module, attribute). Lazy, so ``import pinneapple`` stays cheap and a missing optional
#: dependency in one namespace cannot break the others.
_EXPORTS = {
    "CoordinateSystem": ("pinneapple_core.coordinate_systems", "CoordinateSystem"),
    "Domain": ("pinneapple_core.domain", "Domain"),
    "Interface": ("pinneapple_core.interfaces", "Interface"),
    # the check that closes a set of interfaces: acceptance criterion of phase 02 promises it from this namespace,
    # and a promise in the acceptance list is a specification, not a note
    "check": ("pinneapple_core.interfaces", "check"),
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
