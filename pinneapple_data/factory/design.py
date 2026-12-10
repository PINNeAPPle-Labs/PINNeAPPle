"""The design space of a dataset: parameters with bounds, the constraints that make a design valid, and a sample.

A design is a mapping of parameter values. A *valid* design is one no constraint refuses, and two designs that hash
the same are the same geometry -- which is what makes deduplication a hash check instead of a distance heuristic:

    from pinneapple_data.factory import Bounds, Parameter, DesignSpace, Constraint

    space = DesignSpace(
        [Parameter("diameter", Bounds(0.02, 0.10), unit="m"),
         Parameter("thickness", Bounds(0.002, 0.02), unit="m"),
         Parameter("holes", Bounds(4, 24), kind="int")],
        constraints=[Constraint(lambda d: d["thickness"] < d["diameter"] / 4,
                                "the wall is thinner than a quarter of the diameter")],
    )
    sample = space.sample(100, seed=7)          # 100 valid, distinct designs, or an error saying why not
    sample.designs[0].hash                      # stable across machines and runs

The sampler is SciPy's scrambled Sobol' (or Latin hypercube), seeded: the same seed gives the same designs on any
machine, which is what makes a run reproducible from the manifest alone. The integer parameters are rounded and then
re-checked, because rounding can push a value out of its bounds or across a constraint.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

#: how a parameter's interval is swept
SCALES = ("linear", "log")

#: the samplers, by the name the manifest records
METHODS = ("sobol", "lhs")

#: significant digits a value has when it is hashed: two designs closer than this are the same geometry
HASH_DIGITS = 12


class DesignError(ValueError):
    """The sample asked for cannot be built from this space (too few valid designs, a bad parameter)."""


@dataclass(frozen=True)
class Bounds:
    """The interval a parameter may take, and how it is swept."""

    low: float
    high: float
    scale: str = "linear"

    def __post_init__(self) -> None:
        if self.scale not in SCALES:
            raise ValueError(f"scale {self.scale!r} is not one of {SCALES}")
        if self.low > self.high:
            raise ValueError(f"bounds are low <= high, got [{self.low}, {self.high}]")
        if self.scale == "log" and self.low <= 0:
            raise ValueError("a log scale needs a positive lower bound")

    def unit_value(self, u: float) -> float:
        """The value at ``u`` in [0, 1]: linear or logarithmic between the bounds."""
        if self.scale == "log":
            return float(np.exp(np.log(self.low) + u * (np.log(self.high) - np.log(self.low))))
        return float(self.low + u * (self.high - self.low))

    def contains(self, value: float) -> bool:
        return self.low <= value <= self.high


@dataclass(frozen=True)
class Parameter:
    """One axis of the design space: its name, its interval, its kind and its unit."""

    name: str
    bounds: Bounds
    kind: str = "float"                        # float | int
    unit: str = ""

    def __post_init__(self) -> None:
        if self.kind not in ("float", "int"):
            raise ValueError("a parameter is float or int")
        if not self.name.isidentifier():
            raise ValueError(f"parameter name {self.name!r} is not an identifier")

    def value_at(self, u: float) -> float | int:
        """The value at ``u`` in [0, 1]; an integer parameter is rounded and then held inside its bounds."""
        v = self.bounds.unit_value(u)
        if self.kind == "int":
            v = int(round(v))
            v = min(max(v, int(np.ceil(self.bounds.low))), int(np.floor(self.bounds.high)))
        return v


@dataclass(frozen=True)
class Constraint:
    """A rule a design must satisfy, with the sentence a person reads when it does not."""

    rule: Callable[[Mapping[str, Any]], bool]
    why: str = ""

    def holds(self, design: Mapping[str, Any]) -> bool:
        return bool(self.rule(design))


@dataclass(frozen=True)
class Design:
    """One point of the space: its values, where it came from, and the hash that says it is a distinct geometry."""

    values: Mapping[str, Any]
    index: int = 0

    @property
    def hash(self) -> str:
        """A stable hash of the values at :data:`HASH_DIGITS` significant digits."""
        rounded = {k: round(float(v), HASH_DIGITS) if isinstance(v, (int, float)) else v
                   for k, v in sorted(self.values.items())}
        return hashlib.sha256(json.dumps(rounded, sort_keys=True).encode()).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return {"index": self.index, "hash": self.hash, "values": dict(self.values)}


@dataclass
class Sample:
    """What the sampler produced, and what it had to refuse to get there -- both numbers belong in the manifest."""

    designs: list[Design]
    requested: int
    method: str
    seed: int
    rejected: Counter = field(default_factory=Counter)
    duplicates: int = 0

    def __len__(self) -> int:
        return len(self.designs)

    @property
    def rejection_rate(self) -> float:
        """The share of candidate points a constraint refused: a design space that rejects most of itself is a
        design space whose constraints are wrong, and this number is how that is noticed."""
        tried = self.requested + self.duplicates + sum(self.rejected.values())
        return 0.0 if not tried else sum(self.rejected.values()) / tried

    def to_dict(self) -> dict[str, Any]:
        return {"requested": self.requested, "produced": len(self.designs), "method": self.method,
                "seed": self.seed, "rejected": dict(self.rejected), "duplicates": self.duplicates,
                "rejection_rate": round(self.rejection_rate, 4),
                "designs": [d.to_dict() for d in self.designs]}


class DesignSpace:
    """Parameters, constraints, and the sampler that turns them into valid, distinct designs."""

    def __init__(self, parameters: Sequence[Parameter], constraints: Sequence[Constraint] = (),
                 name: str = "design_space") -> None:
        if not parameters:
            raise DesignError("a design space has at least one parameter")
        names = [p.name for p in parameters]
        if len(set(names)) != len(names):
            raise DesignError(f"duplicate parameter names: {sorted({n for n in names if names.count(n) > 1})}")
        self.parameters = list(parameters)
        self.constraints = list(constraints)
        self.name = name

    # -- the space -------------------------------------------------------------------------------------------------
    @property
    def dimension(self) -> int:
        return len(self.parameters)

    def names(self) -> list[str]:
        return [p.name for p in self.parameters]

    def point(self, u: Sequence[float]) -> dict[str, Any]:
        """The design at the unit-cube point ``u`` (one coordinate per parameter, in order)."""
        return {p.name: p.value_at(float(x)) for p, x in zip(self.parameters, u, strict=True)}

    def violations(self, design: Mapping[str, Any]) -> list[str]:
        """Every reason this design is not valid: a value outside its bounds, or a constraint that refuses it."""
        why = []
        for p in self.parameters:
            v = design.get(p.name)
            if v is None:
                why.append(f"{p.name} is missing")
            elif not p.bounds.contains(float(v)):
                why.append(f"{p.name} = {v} is outside [{p.bounds.low}, {p.bounds.high}]")
        why += [c.why or "a constraint" for c in self.constraints if not c.holds(design)]
        return why

    def valid(self, design: Mapping[str, Any]) -> bool:
        return not self.violations(design)

    # -- the sample ------------------------------------------------------------------------------------------------
    def _unit_cube(self, n: int, method: str, seed: int) -> np.ndarray:
        from scipy.stats import qmc
        if method == "sobol":
            engine = qmc.Sobol(d=self.dimension, scramble=True, seed=seed)
        elif method == "lhs":
            engine = qmc.LatinHypercube(d=self.dimension, scramble=True, seed=seed)
        else:
            raise DesignError(f"unknown sampling method {method!r}; use one of {METHODS}")
        return engine.random(n)

    def sample(self, n: int, *, seed: int = 0, method: str = "sobol", pool: int | None = None,
               start: int = 0) -> Sample:
        """``n`` valid, distinct designs, or a :class:`DesignError` that says how many each constraint refused.

        ``pool`` is how many candidates to draw for the ``n`` wanted (three times by default); a space whose
        constraints refuse most candidates needs a bigger pool, and asking for one is cheaper than discovering it.
        """
        if n < 1:
            raise DesignError("a sample has at least one design")
        # a power of two keeps Sobol' balanced (and quiet: SciPy warns when the count is not one)
        pool = int(pool or (1 << max(5, (4 * n - 1).bit_length())))
        candidates = self._unit_cube(pool, method, seed)

        designs: list[Design] = []
        rejected: Counter = Counter()
        seen: set[str] = set()
        duplicates = 0
        for u in candidates:
            design = self.point(u)
            why = self.violations(design)
            if why:
                rejected.update(why)
                continue
            candidate = Design(design, index=len(designs) + start)
            if candidate.hash in seen:
                duplicates += 1
                continue
            seen.add(candidate.hash)
            designs.append(candidate)
            if len(designs) == n:
                break

        sample = Sample(designs, n, method, seed, rejected, duplicates)
        if len(designs) < n:
            raise DesignError(
                f"only {len(designs)} of the {n} designs asked for could be built from {self.dimension} parameters "
                f"in {pool} candidates: {sum(rejected.values())} were refused and {duplicates} were duplicates "
                f"({dict(rejected.most_common(4))}). Widen the bounds, relax a constraint or raise the pool."
            )
        return sample

    def declaration(self) -> dict[str, Any]:
        """The space as the manifest stores it: the parameters with their bounds and the constraints in words."""
        return {"name": self.name,
                "parameters": [{"name": p.name, "low": p.bounds.low, "high": p.bounds.high,
                                "scale": p.bounds.scale, "kind": p.kind, "unit": p.unit}
                               for p in self.parameters],
                "constraints": [c.why or "an unnamed constraint" for c in self.constraints]}


__all__ = ["SCALES", "METHODS", "HASH_DIGITS", "DesignError", "Bounds", "Parameter", "Constraint", "Design",
           "Sample", "DesignSpace"]
