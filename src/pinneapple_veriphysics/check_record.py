"""One record per check that ran, and the report that groups them.

The vocabulary is the one :mod:`pinneapple_veriphysics.findings` already uses for a case -- ``pass``, ``fail``,
``warning``, ``not run`` -- so a check produced here can sit next to the ones produced by ``pinneapple check``
without a translation table. The rule that comes with it is the same: **a check that did not run is ``not run``**,
never a pass, and it lowers the coverage of the report.

No function here computes a physical quantity or a verdict of its own: :class:`CheckResult` carries values the
verification modules measured, and :class:`CheckReport` counts and orders them.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from .findings import FAIL, NOT_RUN, PASS, SEVERITY, WARNING

__all__ = ["CheckResult", "CheckReport"]

_STATUSES = (PASS, FAIL, WARNING, NOT_RUN)


@dataclass(frozen=True)
class CheckResult:
    """What one check measured, against the criterion it was configured with.

    ``value`` and ``threshold`` are ``None`` when the check did not produce a number -- and then the status is
    ``not run``, because there is nothing to compare. ``message`` says what happened in words, including the reason a
    check could not run.
    """

    name: str
    status: str
    value: float | None = None
    threshold: float | None = None
    unit: str = ""
    message: str = ""
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.status not in _STATUSES:
            raise ValueError(f"status must be one of {_STATUSES}, got {self.status!r}")
        if not self.name:
            raise ValueError("a check needs a name")
        if self.status != NOT_RUN and self.value is None:
            raise ValueError(f"{self.name}: a verdict needs the measured value it is based on")

    @property
    def ran(self) -> bool:
        return self.status != NOT_RUN

    def render(self) -> str:
        if self.status == NOT_RUN:
            return f"[NOT RUN] {self.name}: {self.message or 'no record'}"
        measured = f"{self.value:.6g}"
        if self.unit:
            measured += f" {self.unit}"
        against = "" if self.threshold is None else f" (limit {self.threshold:.6g}{(' ' + self.unit) if self.unit else ''})"
        tail = f" -- {self.message}" if self.message else ""
        return f"[{self.status.upper()}] {self.name}: {measured}{against}{tail}"

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "status": self.status, "value": self.value,
                "threshold": self.threshold, "unit": self.unit, "message": self.message,
                "evidence": list(self.evidence)}


@dataclass(frozen=True)
class CheckReport:
    """The checks that ran on one subject, in the order they were run.

    ``status`` is the worst status present, with three documented exceptions, so that a report never reads better
    than its weakest record:

    * no result at all -> ``not run`` (nothing was checked);
    * every result ``not run`` -> ``not run``;
    * any ``fail`` -> ``fail``.
    """

    title: str
    results: tuple[CheckResult, ...] = ()
    subject: str = ""
    notes: tuple[str, ...] = ()

    @classmethod
    def of(cls, title: str, results: Iterable[CheckResult], *, subject: str = "",
           notes: Sequence[str] = ()) -> CheckReport:
        return cls(title=title, results=tuple(results), subject=subject, notes=tuple(notes))

    @property
    def ran(self) -> tuple[CheckResult, ...]:
        return tuple(r for r in self.results if r.ran)

    @property
    def not_run(self) -> tuple[CheckResult, ...]:
        return tuple(r for r in self.results if not r.ran)

    @property
    def failed(self) -> tuple[CheckResult, ...]:
        return tuple(r for r in self.results if r.status == FAIL)

    @property
    def coverage(self) -> float:
        """Share of the configured checks that produced a verdict. 0.0 when nothing was configured."""
        return len(self.ran) / len(self.results) if self.results else 0.0

    @property
    def status(self) -> str:
        if self.failed:
            return FAIL
        if not self.ran:
            return NOT_RUN
        if any(r.status == WARNING for r in self.results):
            return WARNING
        return PASS

    def sorted(self) -> tuple[CheckResult, ...]:
        """Failures first, passes last -- the order a reviewer reads them in."""
        return tuple(sorted(self.results, key=lambda r: (SEVERITY[r.status], r.name)))

    def render(self, *, include_remediation: bool = True) -> str:
        head = f"{self.title}" + (f" -- {self.subject}" if self.subject else "")
        lines = [head, f"status: {self.status}  coverage: {self.coverage:.0%}"
                      f" ({len(self.ran)} of {len(self.results)} checks produced a verdict)"]
        lines += [f"  {r.render()}" for r in self.sorted()]
        lines += [f"  note: {n}" for n in self.notes]
        if include_remediation:
            lines += ["", self.remediation().render()]
        return "\n".join(lines)

    def remediation(self, *, context=None, budget=None):
        """Explain existing checks without changing the reported status."""
        from .remediation import advise
        return advise(self, context=context, budget=budget)

    def to_dict(self, *, include_remediation: bool = False) -> dict[str, Any]:
        result = {"title": self.title, "subject": self.subject, "status": self.status,
                "coverage": self.coverage, "results": [r.to_dict() for r in self.results],
                "notes": list(self.notes)}
        if include_remediation:
            result["remediation"] = self.remediation().to_dict()
        return result
