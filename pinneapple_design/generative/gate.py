"""The geometry gate: what is checked about a built part before anyone is told it was generated.

Five things are decided here and nothing else, because these are the five a solid can be wrong about without
looking wrong: is it a valid B-rep, does it close, does it have volume, do two components occupy the same space,
and does it meet the constraints the request stated. The numbers come from the kernel (``Build.measurements``),
never from the model; the constraints are the same expression grammar
:class:`pinneapple_design.design_gate.Requirement` uses, so ``"bbox_z <= 3200"`` means the same thing here as in a
design study.

``mesh_ready`` is deliberately absent: whether the part meshes is a question for a mesher, and this module has not
asked one. A key that is not measured is not reported as passed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .compile import Build
from .ir import GeometrySpec

__all__ = ["GeometryCheck", "GeometryVerdict", "geometry_gate"]

PASS, FAIL, NOT_RUN = "pass", "fail", "not_run"


@dataclass(frozen=True)
class GeometryCheck:
    """One question and its answer, with the number it was answered from."""

    name: str
    status: str
    value: float | None = None
    detail: str = ""

    @property
    def failed(self) -> bool:
        return self.status == FAIL

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "status": self.status, "value": self.value, "detail": self.detail}


@dataclass(frozen=True)
class GeometryVerdict:
    """Whether the part may be called generated, and every check that decided it."""

    approved: bool
    checks: tuple[GeometryCheck, ...]
    measurements: dict[str, float] = field(default_factory=dict)

    @property
    def failures(self) -> list[GeometryCheck]:
        return [c for c in self.checks if c.failed]

    def feedback(self) -> str:
        """What to tell the model when the verdict is not approved: the failed checks with their numbers."""
        lines = [f"- {c.name}: {c.status}" + (f" ({c.detail})" if c.detail else "")
                 for c in self.checks if c.status == FAIL]
        measured = ", ".join(f"{k}={v:g}" for k, v in sorted(self.measurements.items()))
        return "The built part was refused:\n" + "\n".join(lines) + f"\nMeasured: {measured}."

    def to_dict(self) -> dict[str, Any]:
        """The validation block a caller publishes: the four booleans that were measured, and the checks behind them."""
        by_name = {c.name: c for c in self.checks}
        return {
            "approved": self.approved,
            "geometry_valid": by_name.get("valid_solid", GeometryCheck("valid_solid", NOT_RUN)).status == PASS,
            # "watertight" in the kernel's terms: every body is a solid (a bounded region), not a surface
            "watertight": by_name.get("solid_body", GeometryCheck("solid_body", NOT_RUN)).status == PASS,
            "interferences": int(self.measurements.get("n_interferences", 0)),
            "constraints_satisfied": all(c.status == PASS for c in self.checks
                                         if c.name.startswith("constraint:")),
            "mesh_ready": None,                       # not measured here; a mesher answers it, not this gate
            "checks": [c.to_dict() for c in self.checks],
        }

    def table(self) -> str:
        lines = [f"{'ok  ' if c.status == PASS else 'FAIL' if c.status == FAIL else '--  '} {c.name}"
                 + (f" = {c.value:g}" if c.value is not None else "") + (f"  ({c.detail})" if c.detail else "")
                 for c in self.checks]
        return "\n".join(lines)


def geometry_gate(build: Build, spec: GeometrySpec) -> GeometryVerdict:
    """Decide whether a built part may be called generated.

    Order matters for the message, not for the decision: solid, closure, volume, interference, then the request's
    own constraints -- the last are only meaningful on a shape that is a solid in the first place.
    """
    from pinneapple_design.design_gate import Requirement

    measurements = dict(build.measurements)
    checks: list[GeometryCheck] = []

    invalid = [name for name, c in build.components.items() if not c.valid]
    checks.append(GeometryCheck("valid_solid", FAIL if invalid else PASS, float(len(invalid)),
                               f"invalid component(s): {', '.join(invalid)}" if invalid else ""))

    open_components = [name for name, c in build.components.items() if not c.closed]
    checks.append(GeometryCheck("solid_body", FAIL if open_components else PASS, float(len(open_components)),
                               f"not a bounded solid: {', '.join(open_components)}" if open_components else ""))

    empty = [name for name, c in build.components.items() if c.volume <= 0.0]
    checks.append(GeometryCheck("positive_volume", FAIL if empty else PASS, float(len(empty)),
                               f"no volume: {', '.join(empty)}" if empty else ""))

    interferences = [f"{a}/{b} overlap {v:g} mm3" for a, b, v in build.interferences]
    checks.append(GeometryCheck("interferences", FAIL if interferences else PASS,
                               float(len(build.interferences)), "; ".join(interferences)))

    for expr in spec.constraints:
        result = Requirement.hard(expr, name=f"constraint:{expr}").check(measurements)
        status = {PASS: PASS, FAIL: FAIL}.get(result.status, NOT_RUN)
        detail = result.reason
        if status == NOT_RUN and not detail:
            detail = "the build does not report a value this constraint reads"
        checks.append(GeometryCheck(f"constraint:{expr}", status, result.value, detail))

    approved = all(c.status == PASS for c in checks) and bool(build.components)
    return GeometryVerdict(approved=approved, checks=tuple(checks), measurements=measurements)
