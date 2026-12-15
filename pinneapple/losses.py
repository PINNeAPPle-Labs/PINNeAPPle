"""``pp.losses``: the terms a physics loss is made of, the balancers that weight them, and the record.

Two things already existed in different packages and neither was reachable by the name a user types.
``pinneapple_core.loss`` holds the terms as plain functions (``pde``, ``boundary``, ``conservation``,
``energy``, ``symmetry``, ``supervised``, ``inverse``, ``combine``) with a ``Balancer`` protocol;
``pinneapple_neural.trainer`` holds the weighting schemes (GradNorm, SoftAdapt, ReLoBRaLo, NTK, loss
ratio, self-adaptive, the automatic one). This module is the door onto both, and it re-exports the
same objects — a second implementation with the same name would mean two answers to "what is the
boundary-condition loss".

The third piece is new and is the reason the module exists: :class:`LossTracker`. A combined loss is
one number, and one number is what a reader cannot diagnose. The tracker records, per step and per
term, the value, the weight in force and the norm of the gradient the term contributed — measured, not
inferred, because a term whose gradient norm collapses is no longer training anything whatever its
weight says.

    import pinneapple as pp

    pp.losses.balancers()                       # what weighting schemes exist, by name
    pp.losses.pde(residual)                     # a term, from pinneapple_core.loss

    tracker = pp.losses.LossTracker(parameters=model.parameters())
    tracker.record({"pde": l_pde, "bc": l_bc}, weights={"pde": 1.0, "bc": 10.0})
    tracker.dominant()                          # which term is carrying the loss today
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # the names are resolved lazily below; this is what they are
    from pinneapple_core.loss import (
        Balancer,
        boundary,
        combine,
        conservation,
        energy,
        initial,
        interface,
        inverse,
        list_strategies,
        pde,
        supervised,
        symmetry,
    )
    from pinneapple_core.loss_tracking import LossTracker, TermRecord

__all__ = [
    # the terms, from pinneapple_core.loss
    "pde",
    "boundary",
    "initial",
    "interface",
    "conservation",
    "energy",
    "symmetry",
    "supervised",
    "inverse",
    "combine",
    "Balancer",
    "list_strategies",
    # the record
    "LossTracker",
    "TermRecord",
    # the weighting schemes, discovered rather than listed by hand
    "balancers",
]

_EXPORTS = {
    name: ("pinneapple_core.loss", name)
    for name in (
        "pde",
        "boundary",
        "initial",
        "interface",
        "conservation",
        "energy",
        "symmetry",
        "supervised",
        "inverse",
        "combine",
        "Balancer",
        "list_strategies",
    )
}
_EXPORTS["LossTracker"] = ("pinneapple_core.loss_tracking", "LossTracker")
_EXPORTS["TermRecord"] = ("pinneapple_core.loss_tracking", "TermRecord")

#: The weighting schemes, as the attribute name in ``pinneapple_neural.trainer``. Listed here rather
#: than discovered by a name pattern, because a pattern would pick up the config dataclasses and the
#: hooks that are not balancers, and a table that says "these seven" is a stronger statement.
_BALANCERS = {
    "gradnorm": "GradNormBalancer",
    "softadapt": "SoftAdapt",
    "relobralo": "ReLoBRaLo",
    "ntk": "NTKWeightBalancer",
    "loss_ratio": "LossRatioBalancer",
    "self_adaptive": "SelfAdaptiveWeights",
    "automatic": "AutoBalancer",
}


def balancers() -> dict[str, Any]:
    """The weighting schemes that exist, by the short name a config would use."""
    module = importlib.import_module("pinneapple_neural.trainer")
    found = {}
    for short, attribute in _BALANCERS.items():
        value = getattr(module, attribute, None)
        if value is not None:
            found[short] = value
    return found


def balancer(name: str, **kwargs: Any) -> Any:
    """One weighting scheme by name. An unknown name lists what there is instead of guessing."""
    available = balancers()
    if name not in available:
        raise KeyError(
            f"no balancer {name!r}; the ones this build has are {', '.join(sorted(available))}"
        )
    return available[name](**kwargs)


def __getattr__(name: str) -> Any:
    if name == "balancers":
        return balancers
    if name == "balancer":
        return balancer
    if name in _EXPORTS:
        module_name, attribute = _EXPORTS[name]
        value = getattr(importlib.import_module(module_name), attribute)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'pinneapple.losses' has no attribute '{name}'")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | {"balancer"})
