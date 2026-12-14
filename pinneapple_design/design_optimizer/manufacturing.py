"""What the shop floor can actually make, as a constraint the optimiser has to satisfy and not a preference it may trade.

A design optimiser that only penalises an unmakeable design will still return it: a penalty is a term in an objective,
and an objective can be bought back by a better number somewhere else. The designs that come out of that are the ones
nobody can build, and the failure shows up in manufacturing rather than in the report.

So a manufacturing rule here produces a **violation**, and the violation enters ``Evaluations.feasible`` the same way
an output limit does — a design that breaks a minimum wall thickness is not on the front, whatever its drag.

The vocabulary is deliberately small and each kind is a statement about the design vector:

``minimum`` / ``maximum``
    a stock size, a wall thickness, a machinable draft: ``variable >= value`` or ``<= value``.
``step``
    what the tooling comes in — a plate thickness, a fastener size. A design between two steps cannot be made, and
    how far between them it is *is* the violation.
``ratio``
    a proportion that has to hold, given as a band: a draft angle, an aspect ratio the process can draw.
``smoothness``
    the total variation of a run of variables has to stay under a limit: a profile with a kink is a profile that needs
    a second operation.

    from pinneapple_design.design_optimizer.manufacturing import Manufacturing, Rule

    shop = Manufacturing((Rule("minimum", ("wall",), value=0.002, unit="m", label="minimum wall"),
                          Rule("step", ("plate",), value=0.005, unit="m", label="stock plate")))
    shop.violations(X)      # (n, 2), zero where the design can be built
    shop.reasons(X[0])      # ['minimum wall: 0.0012 m is 0.0008 m below 0.002 m']
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

#: The rule kinds. Each one is a statement about the design vector, which is what makes it checkable before anything is
#: solved -- and what makes it different from an output limit, which needs the solver to have run.
KINDS: tuple[str, ...] = ("minimum", "maximum", "step", "ratio", "smoothness")

#: Which fields each kind needs. Checked when the rule is built, so a rule that cannot be evaluated never reaches a
#: study and then fails quietly by returning zero.
NEEDS: dict[str, tuple[str, ...]] = {"minimum": ("value",), "maximum": ("value",), "step": ("value",),
                                     "ratio": ("low", "high"), "smoothness": ("value",)}


@dataclass(frozen=True)
class Rule:
    """One manufacturing rule on the design vector."""

    kind: str
    variables: tuple[str, ...]
    value: float | None = None
    low: float | None = None
    high: float | None = None
    unit: str = ""
    label: str = ""

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown manufacturing rule {self.kind!r}; the kinds are {', '.join(KINDS)}")
        if not self.variables:
            raise ValueError(f"a {self.kind!r} rule has to name the variable(s) it constrains")
        missing = [name for name in NEEDS[self.kind] if getattr(self, name) is None]
        if missing:
            raise ValueError(f"a {self.kind!r} rule needs {', '.join(missing)}")
        if self.kind in ("step",) and float(self.value or 0.0) <= 0:
            raise ValueError("a step rule needs a positive step")
        if self.kind == "ratio" and float(self.low or 0.0) > float(self.high or 0.0):
            raise ValueError(f"the ratio band {self.low} .. {self.high} is empty")
        if self.kind == "ratio" and len(self.variables) != 2:
            raise ValueError("a ratio rule compares exactly two variables")

    def describe(self) -> str:
        name = self.label or " ".join(self.variables)
        u = f" {self.unit}".rstrip()
        if self.kind == "minimum":
            return f"{name}: {', '.join(self.variables)} >= {self.value:g}{u}"
        if self.kind == "maximum":
            return f"{name}: {', '.join(self.variables)} <= {self.value:g}{u}"
        if self.kind == "step":
            return f"{name}: {', '.join(self.variables)} on a {self.value:g}{u} step"
        if self.kind == "ratio":
            return f"{name}: {self.variables[0]}/{self.variables[1]} in {self.low:g} .. {self.high:g}"
        return f"{name}: total variation of {', '.join(self.variables)} <= {self.value:g}{u}"

    # -- the arithmetic -------------------------------------------------------
    def violation(self, columns: dict[str, np.ndarray]) -> np.ndarray:
        """How far the designs are from being makeable, normalised so that 0 is makeable and 1 is "off by the whole
        bound". Signed like every other violation in this package: never negative."""
        if self.kind in ("minimum", "maximum"):
            x = columns[self.variables[0]]
            if self.kind == "minimum":
                gap = float(self.value) - x
            else:
                gap = x - float(self.value)
            scale = abs(float(self.value)) or 1.0
            return np.maximum(gap, 0.0) / scale
        if self.kind == "step":
            step = float(self.value)
            x = np.asarray(columns[self.variables[0]], dtype=float)
            off = np.abs(x / step - np.round(x / step)) * step          # distance to the nearest makeable size
            return off / step
        if self.kind == "ratio":
            top, bottom = columns[self.variables[0]], columns[self.variables[1]]
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(np.abs(bottom) > 0, top / np.where(bottom == 0, 1.0, bottom), np.inf)
            below = np.maximum(float(self.low) - ratio, 0.0) / (abs(float(self.low)) or 1.0)
            above = np.maximum(ratio - float(self.high), 0.0) / (abs(float(self.high)) or 1.0)
            return np.maximum(below, above)
        # smoothness: the variation along the run of variables, in the same units they are given in
        stack = np.column_stack([np.asarray(columns[name], dtype=float) for name in self.variables])
        if stack.shape[1] < 2:
            return np.zeros(stack.shape[0])
        variation = np.sum(np.abs(np.diff(stack, axis=1)), axis=1)
        return np.maximum(variation - float(self.value), 0.0) / (abs(float(self.value)) or 1.0)

    def reason(self, design: dict[str, float]) -> str | None:
        """Why one design breaks this rule, in the rule's own words, or ``None`` when it does not."""
        values = {name: float(design[name]) for name in self.variables if name in design}
        if len(values) < len(self.variables):
            return f"{self.describe()} — the design does not carry {', '.join(set(self.variables) - set(values))}"
        if self.kind == "minimum" and values[self.variables[0]] < float(self.value):
            return (f"{self.describe()} — {values[self.variables[0]]:.6g}{self.unit} is "
                    f"{float(self.value) - values[self.variables[0]]:.3g} below the minimum")
        if self.kind == "maximum" and values[self.variables[0]] > float(self.value):
            return (f"{self.describe()} — {values[self.variables[0]]:.6g}{self.unit} is "
                    f"{values[self.variables[0]] - float(self.value):.3g} above the maximum")
        if self.kind == "step":
            step = float(self.value)
            x = values[self.variables[0]]
            if abs(x / step - round(x / step)) > 1e-9:
                nearest = round(x / step) * step
                return f"{self.describe()} — {x:.6g}{self.unit} is between {nearest:.6g} and {nearest + step:.6g}"
        if self.kind == "ratio":
            top, bottom = values[self.variables[0]], values[self.variables[1]]
            if abs(bottom) < 1e-12:
                return f"{self.describe()} — {self.variables[1]} is zero, so the ratio is not defined"
            ratio = top / bottom
            if not float(self.low) <= ratio <= float(self.high):
                return f"{self.describe()} — the ratio is {ratio:.4g}"
        if self.kind == "smoothness":
            stack = [values[name] for name in self.variables]
            variation = float(np.sum(np.abs(np.diff(stack))))
            if variation > float(self.value):
                return f"{self.describe()} — the variation is {variation:.6g}{self.unit}"
        return None

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "variables": list(self.variables), "value": self.value, "low": self.low,
                "high": self.high, "unit": self.unit, "label": self.label, "text": self.describe()}

    @classmethod
    def from_dict(cls, data: Any) -> Rule:
        data = dict(data or {})
        unknown = sorted(set(data) - {"kind", "variables", "value", "low", "high", "unit", "label", "text"})
        if unknown:
            raise ValueError(f"unknown manufacturing rule field(s) {unknown}")
        return cls(kind=str(data["kind"]), variables=tuple(data["variables"]), value=data.get("value"),
                   low=data.get("low"), high=data.get("high"), unit=str(data.get("unit", "")),
                   label=str(data.get("label", "")))


@dataclass(frozen=True)
class Manufacturing:
    """The rules a design has to satisfy to be built, and the check that they can be evaluated at all."""

    rules: tuple[Rule, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        names = [r.label or " ".join(r.variables) for r in self.rules]
        duplicated = sorted({n for n in names if names.count(n) > 1})
        if duplicated:
            raise ValueError(f"two manufacturing rules share a name {duplicated}; the violations are a matrix and "
                             "a duplicated name makes two columns indistinguishable")

    @property
    def variables(self) -> tuple[str, ...]:
        seen: list[str] = []
        for rule in self.rules:
            for name in rule.variables:
                if name not in seen:
                    seen.append(name)
        return tuple(seen)

    def names(self) -> list[str]:
        return [r.label or " ".join(r.variables) for r in self.rules]

    def check(self, space: Any) -> Manufacturing:
        """Refuse a rule naming a variable the design space does not have — before anything is solved."""
        known = set(getattr(space, "names", ()) or ())
        if not known:
            return self
        missing = [name for name in self.variables if name not in known]
        if missing:
            raise ValueError(f"manufacturing rule(s) constrain {', '.join(missing)}, which the design space does not "
                             f"vary: it has {', '.join(sorted(known))}")
        return self

    def violations(self, X: Any, names: Sequence[str]) -> np.ndarray:
        """The ``(n, len(rules))`` violation matrix, zero where the design can be built."""
        matrix = np.atleast_2d(np.asarray(X, dtype=float))
        columns = {name: matrix[:, i] for i, name in enumerate(names)}
        if not self.rules:
            return np.zeros((matrix.shape[0], 0))
        return np.stack([rule.violation(columns) for rule in self.rules], 1)

    def reasons(self, design: dict[str, Any]) -> list[str]:
        """Everything about this design that cannot be made, in the rules' own words."""
        return [text for rule in self.rules if (text := rule.reason(design)) is not None]

    def report(self, X: Any, names: Sequence[str]) -> list[dict[str, Any]]:
        """Per design, the rules it breaks and by how much — the manufacturing half of a feasibility report."""
        matrix = np.atleast_2d(np.asarray(X, dtype=float))
        out = []
        for i, row in enumerate(matrix):
            design = {name: float(row[j]) for j, name in enumerate(names)}
            out.append({"index": i, "makeable": not self.reasons(design), "violated": self.reasons(design),
                        "violation": [float(v) for v in self.violations(row[None, :], names)[0]]})
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"rules": [r.to_dict() for r in self.rules], "names": self.names(),
                "variables": list(self.variables)}

    @classmethod
    def from_dict(cls, data: Any) -> Manufacturing:
        return cls(tuple(Rule.from_dict(r) for r in (dict(data or {}).get("rules") or ())))
