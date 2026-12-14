"""Variants without another model call: sample the declared ranges, build, gate.

One model call designs the family (the operations, the parameters, which parameters carry a range); this module
walks that family deterministically. A Latin hypercube splits each varying parameter's range into ``n`` equal
strata and visits each stratum once, so ten variants span the box instead of clustering -- and the same seed
gives the same ten. Every variant is built and gated by the same code as the nominal part: a variant is only
listed as approved if its own solid passed.
"""
from __future__ import annotations

import random
from collections.abc import Mapping

from .ir import GeometrySpec

__all__ = ["sample_variants", "default_variant"]


def default_variant(spec: GeometrySpec, *, overrides: Mapping[str, float] | None = None) -> dict[str, float]:
    """The declared values themselves, with any overrides applied."""
    return spec.values(overrides)


def sample_variants(spec: GeometrySpec, n: int, *, seed: int = 0,
                   ranges: Mapping[str, tuple[float, float]] | None = None) -> list[dict[str, float]]:
    """``n`` parameter sets inside the declared ranges, deterministically from ``seed``.

    ``ranges`` replaces or adds ranges for particular parameters (``{"length": (2000, 3400)}``); a parameter that
    has neither a declared range nor an override is held at its value, so it is the same in every variant.
    Raises ``ValueError`` when nothing varies -- ``n`` identical parts are not variants.
    """
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    varying: dict[str, tuple[float, float]] = {}
    for name, p in spec.parameters.items():
        if p.varies:
            varying[name] = (float(p.low), float(p.high))  # type: ignore[arg-type]
    for name, bounds in (ranges or {}).items():
        if name not in spec.parameters:
            raise ValueError(f"range for {name!r}, which the specification does not declare "
                             f"(declared: {sorted(spec.parameters)})")
        low, high = float(bounds[0]), float(bounds[1])
        if not low < high:
            raise ValueError(f"range for {name!r}: low {low} is not below high {high}")
        varying[name] = (low, high)
    if not varying:
        raise ValueError("no parameter carries a range (low/high); there is nothing to vary -- "
                         "declare low and high on the parameters that should move")

    rng = random.Random(seed)
    names = sorted(varying)
    # one permutation per parameter: each of the n strata is visited exactly once
    strata = {name: rng.sample(range(n), n) for name in names}
    base = spec.values()
    out: list[dict[str, float]] = []
    for i in range(n):
        values = dict(base)
        for name in names:
            low, high = varying[name]
            u = (strata[name][i] + rng.random()) / n
            values[name] = low + u * (high - low)
        out.append(values)
    return out
