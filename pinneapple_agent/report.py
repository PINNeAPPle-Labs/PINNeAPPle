"""The report, and the one thing it cannot say: APPROVED over a check that failed.

An :class:`EngineeringReport` is written from what the run recorded — the calls, their declared decisions, the trust
report the validation step built — and its decision is a *property*, computed from those objects. There is no
``decision`` field to set, so a caller cannot write "approved" over a failed check even by mistake, and the two
places that print a decision (``to_markdown`` and ``to_dict``) both read the property. The rule it enforces is the
library's, not this package's: the trust layer decides (``TrustReport.decisao``), and the report narrows it — a run
that is missing a required tool, has a failed call, or quotes a number no tool returned can be at best ``REVIEW``.

Nothing here re-judges a check. The statuses come from :class:`pinneapple_analysis.trust.trust_report.TrustReport`,
built by :mod:`pinneapple_intent` from the study's own checks and extended, never relaxed, by the agent's extra steps
(the surrogate's held-out error and the solver at the optimum).

    report = EngineeringReport(intent=text, calls=log.calls, validation=trust, required=("problem", "simulate"))
    report.decision        # APPROVED only if the trust layer approved and every step above holds
    report.blockers        # why it is not APPROVED, in the order a reader should act on them
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

from pinneapple_analysis.trust.trust_report import APPROVED, REVIEW, TrustReport
from pinneapple_core.jsonable import to_jsonable

from .log import ToolCall

UNSUPPORTED = "unsupported"
_NUM = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
_HEX_ID = re.compile(r"\b[0-9a-f]{16,}\b")
# Two runs of one report may differ in the last digits of a float that went through JSON; anything inside this
# tolerance is the same number, anything outside it is a number no tool returned.
RTOL = 5e-3


@dataclass(frozen=True)
class EngineeringReport:
    """What one agent run delivered: the request, the calls, the validation, and the decision that follows.

    ``required`` is the tools the plan committed to; a required tool that did not run or that failed is a blocker.
    ``quantities``, ``assumptions``, ``limitations`` and ``references`` come from the compiled contract, so the report
    states the physics it stands on instead of restating it in prose.
    """
    intent: str
    contract_id: str = ""
    family: str = ""
    mode: str = ""
    title: str = ""
    qoi: dict[str, Any] = field(default_factory=dict)          # name, label, unit, value, rung
    calls: tuple[ToolCall, ...] = ()
    validation: TrustReport | None = None
    required: tuple[str, ...] = ()
    quantities: tuple[dict[str, Any], ...] = ()
    assumptions: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    references: tuple[str, ...] = ()
    ladder: tuple[dict[str, Any], ...] = ()
    optimization: dict[str, Any] | None = None
    surrogate: dict[str, Any] | None = None
    notes: tuple[str, ...] = ()
    files: dict[str, str] = field(default_factory=dict)
    wall_s: float = 0.0
    #: numbers the report quotes that no call returned (empty: the report only repeats what the tools measured)
    unsupported: tuple[str, ...] = field(default=(), init=False)
    #: the numbers the calls returned or the request stated; kept so a reader can re-audit without re-running
    allowed: tuple[float, ...] = field(default=(), init=False)

    def __post_init__(self) -> None:
        allowed = _numbers([c.to_dict() for c in self.calls]) + _numbers(self.intent) + _numbers(self.wall_s)
        # the table numbers the steps from one, so both spellings of a step are numbers the log can support
        allowed += [float(c.step + 1) for c in self.calls]
        object.__setattr__(self, "allowed", tuple(sorted(set(allowed))))
        object.__setattr__(self, "unsupported", tuple(_unsupported(self._audited(), self.allowed)))

    # ------------------------------------------------------------------ the decision
    @property
    def validation_decision(self) -> str:
        """What the trust layer said, or "" when no validation step ran."""
        return "" if self.validation is None else self.validation.decisao

    @property
    def missing(self) -> list[str]:
        """The tools the plan committed to that did not run. The report step is not one of them: it is the one
        writing the report, so it is never in the evidence the report rests on."""
        ran = {c.tool for c in self.calls if c.ok}
        return [tool for tool in self.required if tool not in ran and tool != "report"]

    @property
    def failed(self) -> list[str]:
        return [f"{c.tool}: {c.error or 'failed'}" for c in self.calls if not c.ok]

    @property
    def decision(self) -> str:
        """The trust layer's decision, narrowed — never widened — by what the run itself could not show."""
        if self.validation is None:
            return REVIEW
        verdict = self.validation.decisao
        if verdict == APPROVED and (self.missing or self.failed or self.unsupported):
            return REVIEW
        return verdict

    @property
    def approved(self) -> bool:
        return self.decision == APPROVED

    @property
    def blockers(self) -> list[str]:
        """Everything standing between this run and APPROVED, the trust layer's own reasons first."""
        out: list[str] = []
        if self.validation is None:
            out.append("no validation step ran: nothing compared the numbers against a check")
        else:
            out += list(self.validation.motivos)
        out += [f"the required tool {tool!r} did not run" for tool in self.missing]
        out += [f"a step failed ({item})" for item in self.failed]
        out += [f"the report quotes {token!r}, which no tool returned" for token in self.unsupported]
        out += list(self.notes)
        return out

    @property
    def checks(self) -> list[dict[str, Any]]:
        return [] if self.validation is None else [c.__dict__ for c in self.validation.checks]

    # ------------------------------------------------------------------ documents
    def to_dict(self) -> dict[str, Any]:
        return to_jsonable({
            "schema": "pinneapple.agent.report/1",
            "intent": self.intent,
            "contract_id": self.contract_id,
            "family": self.family,
            "mode": self.mode,
            "title": self.title,
            "decision": self.decision,
            "approved": self.approved,
            "blockers": self.blockers,
            "qoi": self.qoi,
            "validation": None if self.validation is None else self.validation.to_dict(),
            "required": list(self.required),
            "quantities": list(self.quantities),
            "ladder": list(self.ladder),
            "optimization": self.optimization,
            "surrogate": self.surrogate,
            "notes": list(self.notes),
            "files": dict(self.files),
            "wall_s": self.wall_s,
            "unsupported": list(self.unsupported),
            "calls": [c.to_dict() for c in self.calls],
        }, digits=6)

    def to_markdown(self) -> str:
        parts = self._header()
        if not self.approved:
            parts += ["", "**Why not approved:**", ""] + [f"- {b}" for b in self.blockers]
        return "\n".join(parts + [""] + self._sections() + [""] + self._files()).strip() + "\n"

    def _files(self) -> list[str]:
        """Where the run left its files. Kept out of the number audit: a path is not a claim about the physics."""
        if not self.files:
            return []
        return ["## Files", ""] + [f"- {name}: `{path}`" for name, path in sorted(self.files.items())]

    def _header(self) -> list[str]:
        verdict = self.decision
        lines = [f"# {self.title or self.family or 'Engineering study'}", "",
                 f"**Decision:** {verdict}" + (" — approved by the trust layer" if verdict == APPROVED else ""), "",
                 "> " + (self.intent.strip() or "(no request recorded)"), "",
                 f"**Contract** `{self.contract_id}` · family `{self.family}` · mode `{self.mode}`"]
        if self.qoi.get("value") is not None:
            unit = self.qoi.get("unit") or ""
            lines.append(f"**{self.qoi.get('label') or self.qoi.get('name')}**: "
                         f"`{self.qoi['value']:.6g} {unit}` from the {self.qoi.get('rung')} rung")
        return lines

    def _audited(self) -> str:
        """What the report states, except the decision and the reasons for it: those are what the audit produces, so
        auditing them would be the audit arguing with itself."""
        kept = [line for line in self._header() if not line.startswith("**Decision:**")]
        return _without_ids("\n".join(kept + self._sections()))

    def _sections(self) -> list[str]:
        lines = ["## What the agent did", "",
                 "| step | tool | inputs | decision | time |", "|---|---|---|---|---|"]
        for call in self.calls:
            given = ", ".join(f"{k}={_short(v)}" for k, v in call.inputs.items()) or "—"
            decision = call.decision if call.ok else f"**failed** — {call.error}"
            lines.append(f"| {call.step + 1} | `{call.tool}` | {given} | {decision} | {call.seconds:.2f} s |")
        if self.quantities:
            lines += ["", "## Every value the study used", "", "| quantity | value | where it came from |",
                      "|---|---|---|"]
            for row in self.quantities:
                lines.append(f"| {row.get('name')} | {row.get('value')} | {row.get('provenance') or '?'} |")
        if self.checks:
            lines += ["", "## The checks behind the decision", "",
                      "| check | status | critical | value | limit |", "|---|---|---|---|---|"]
            for c in self.checks:
                value = "—" if c.get("value") is None else f"{c['value']:g}"
                limit = "—" if c.get("limit") is None else f"{c['limit']:g}"
                lines.append(f"| {c.get('name')} | {c.get('status')} | {'yes' if c.get('critical') else 'no'} | "
                             f"{value} | {limit} |")
        if self.ladder:
            lines += ["", "## The ladder", "", "| rung | what it is | decision |", "|---|---|---|"]
            for rung in self.ladder:
                lines.append(f"| {rung.get('name')} | {rung.get('label')} | {rung.get('decision') or '—'} |")
        if self.optimization:
            opt = self.optimization
            lines += ["", "## The design question", "",
                      f"- searched: `{opt.get('variable')}` over the family's range "
                      + (f"`{opt.get('lo'):g}` to `{opt.get('hi'):g} m`" if opt.get("lo") is not None else ""),
                      f"- reported: `{opt.get('shown')}` — {opt.get('reason') or ''}".rstrip(),
                      f"- the closed form said `{opt.get('analytic_qoi'):g} {opt.get('qoi_unit')}`, the solver "
                      f"`{opt.get('solver_qoi'):g} {opt.get('qoi_unit')}` "
                      f"(relative error {opt.get('relative_error', 0):g})"
                      if opt.get("solver_qoi") is not None else "- the solver did not confirm it"]
        if self.surrogate:
            lines += ["", "## The surrogate", "",
                      f"- trained on `{self.surrogate.get('n_designs')}` solver runs, mean relative error on the "
                      f"held-out designs `{self.surrogate.get('held_out_relative_error', 0):g}` "
                      f"against a tolerance of `{self.surrogate.get('tolerance', 0):g}`",
                      f"- {self.surrogate.get('note') or ''}".rstrip()]
        for title, items in (("What this study does not cover", self.limitations),
                             ("Assumptions", self.assumptions),
                             ("References", self.references)):
            if items:
                lines += ["", f"## {title}", ""] + [f"- {item}" for item in items]
        return lines

    def write(self, out_dir: str) -> dict[str, str]:
        """Write ``report.md``, ``calls.jsonl`` and ``agent.json``; the decision in all three is the property."""
        os.makedirs(out_dir, exist_ok=True)
        report_path = os.path.join(out_dir, "report.md")
        with open(report_path, "w", encoding="utf-8") as handle:
            handle.write(self.to_markdown())
        calls_path = os.path.join(out_dir, "calls.jsonl")
        with open(calls_path, "w", encoding="utf-8") as handle:
            for call in self.calls:
                handle.write(json.dumps(call.to_dict()) + "\n")
        agent_path = os.path.join(out_dir, "agent.json")
        with open(agent_path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2)
        written = {"report": report_path, "calls": calls_path, "agent": agent_path}
        self.files.update(written)  # the report lists the files it wrote next to the ones the tools wrote
        return written


# ================================================================================================ the audit
def _numbers(obj: Any) -> list[float]:
    """Every number in ``obj``: floats and ints as such, and the numbers inside strings."""
    out: list[float] = []
    if isinstance(obj, dict):
        for value in obj.values():
            out += _numbers(value)
    elif isinstance(obj, (list, tuple, set)):
        for value in obj:
            out += _numbers(value)
    elif isinstance(obj, bool):
        return out
    elif isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, str):
        out += [float(t) for t in _NUM.findall(obj)]
    return out


def _without_ids(text: str) -> str:
    """Drop the contract/run hashes before auditing: their hex digits are not numbers a reader could mistake."""
    return _HEX_ID.sub("(id)", text)

def _unsupported(text: str, allowed: list[float] | tuple[float, ...]) -> list[str]:
    """The numbers in ``text`` that match nothing the calls returned (within :data:`RTOL`, or as a rounding)."""
    if not allowed:
        return [t for t in _NUM.findall(text)]
    bad: list[str] = []
    for token in _NUM.findall(text):
        value = float(token)
        decimals = len(token.split(".")[1]) if "." in token else 0
        for known in allowed:
            if abs(known - value) <= max(RTOL * abs(known), 0.5 * 10 ** (-decimals)):
                break
        else:
            bad.append(token)
    return bad


def _short(value: Any, limit: int = 32) -> str:
    text = str(to_jsonable(value, digits=4))
    return text if len(text) <= limit else text[: limit - 1] + "…"


__all__ = ["EngineeringReport", "UNSUPPORTED", "RTOL"]
