"""A plain-language summary of a report, which may not say anything the report does not say.

Several outputs hand the user a stack of scores, components and checklists to
read: the veriphysics ``DecisionRecord`` and ``evidence_report``, the trust
report in :mod:`pinneapple_analysis.trust.trust_report`, ``pinneapple_lab``'s
``write_report`` and ``plan_experiment``, and ``physics_audit.diagnose`` /
``recommend``. This module adds the optional section they all lack -- an
executive summary and a next action -- under two rules that make it safe to
publish:

1. **Every number in the prose must be a number of the report.** A summary is
   rejected if it quotes a value the report does not carry, so a model cannot
   invent a score that flatters the result.
2. **The prose cannot change the verdict.** :func:`summarise` never touches the
   report it reads, and a summary that names a verdict other than the report's
   own is rejected outright.

What is rejected is reported with its reason, never silently trimmed into
something that passes.

Two of those outputs call this directly: ``TrustReport.model_summary`` in
:mod:`pinneapple_analysis.trust.trust_report` and ``write_report(..., llm=)`` in
:mod:`pinneapple_lab.reports`. The others (the veriphysics ``DecisionRecord``,
``plan_experiment``, ``physics_audit.diagnose``) pass the dict they would render
-- that is all :func:`summarise` needs, so each can adopt it without a change here.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .assist import LLMAssist, propose_and_check, ProposalSchema, SchemaField

__all__ = ["Summary", "summarise", "report_numbers"]

_SYSTEM = (
    "You write the executive summary of an engineering verification report, for a reader who will not read the "
    "tables. Answer only JSON: {\"summary\": text, \"next_action\": text}. Rules, which are checked afterwards: "
    "quote only numbers that appear in the report you are given, and never state or imply a verdict different "
    "from the one the report already has. Two or three sentences for the summary, one for the next action. "
    "No preamble, no headings, no markdown."
)

_VERDICTS = {
    "approved": "approved", "aprovado": "approved", "aprovada": "approved",
    "reject": "reject", "rejected": "reject", "rejeitado": "reject", "rejeitada": "reject", "reprovado": "reject",
}

_NUMBER = re.compile(r"-?\d+(?:[.,]\d+)?")


@dataclass
class Summary:
    """What :func:`summarise` returned. ``accepted`` false means do not publish it."""

    text: str = ""
    next_action: str = ""
    accepted: bool = False
    problems: list[str] = field(default_factory=list)
    unchecked_numbers: list[str] = field(default_factory=list)
    conversation_id: int | None = None

    def to_markdown(self, heading: str = "Model summary") -> str:
        """The section as it belongs in a report, with the conversation it came from."""
        if not self.accepted:
            return ""
        lines = [f"## {heading}", "", self.text.strip()]
        if self.next_action.strip():
            lines += ["", f"**Next action:** {self.next_action.strip()}"]
        if self.conversation_id is not None:
            lines += ["", f"<sub>Generated from conversation #{self.conversation_id}; every number above is a "
                          "field of this report.</sub>"]
        return "\n".join(lines) + "\n"


def report_numbers(report: Any) -> set[float]:
    """Every number the report carries, at any depth."""
    out: set[float] = set()

    def walk(node: Any) -> None:
        if isinstance(node, bool) or node is None:
            return
        if isinstance(node, (int, float)):
            out.add(float(node))
        elif isinstance(node, str):
            for m in _NUMBER.finditer(node):
                try:
                    out.add(float(m.group(0).replace(",", ".")))
                except ValueError:
                    pass
        elif isinstance(node, dict):
            for k, v in node.items():
                walk(k)
                walk(v)
        elif isinstance(node, (list, tuple, set)):
            for v in node:
                walk(v)

    walk(report)
    return out


def _as_float(text: str) -> float | None:
    try:
        return float(text.replace(",", "."))
    except ValueError:
        return None


def _quoted(prose: str, values: set[float]) -> list[str]:
    """Numbers in the prose that the report does not carry.

    A value matches when the report holds it, or holds it as a fraction where the
    prose wrote a percentage (0.48 for "48%"). Rounding is compared at the
    precision the prose used, so "0.8" matches a report's 0.8123.
    """
    missing: list[str] = []
    for match in _NUMBER.finditer(prose):
        token = match.group(0)
        n = _as_float(token)
        if n is None:
            continue
        decimals = len(token.split(".")[-1].split(",")[-1]) if ("." in token or "," in token) else 0
        if _holds(n, decimals, values):
            continue
        missing.append(token)
    return missing


def _holds(n: float, decimals: int, values: set[float]) -> bool:
    for v in values:
        for candidate in (v, v * 100.0):
            if round(candidate, decimals) == n:
                return True
    return False


def _verdict_conflict(prose: str, verdict: str | None) -> str | None:
    """A verdict word in the prose that is not the report's own."""
    if not verdict:
        return None
    own = _VERDICTS.get(str(verdict).strip().lower())
    for word, meaning in _VERDICTS.items():
        if re.search(rf"\b{re.escape(word)}\b", prose, re.I) and meaning != own:
            return f"the summary says {word!r}, but the report's verdict is {verdict!r}"
    return None


def summarise(
    llm: LLMAssist,
    report: Any,
    *,
    verdict: str | None = None,
    heading: str = "Model summary",
    module: str = "pinneapple_llm.report_summary",
) -> Summary:
    """Ask for a plain-language summary of ``report`` and publish it only if it is faithful.

    ``report`` is whatever the caller would render -- a dict from
    ``TrustReport.to_dict()``, a ``DecisionRecord`` as a dict, a lab report
    section. ``verdict`` is the report's own decision string, when it has one;
    it is what a summary naming a different verdict is rejected against.

    Returns a :class:`Summary` whose ``accepted`` is false when the model quoted
    a number the report does not carry, or claimed a verdict the report does not
    have. The reasons are in ``problems``; nothing is silently edited.
    """
    values = report_numbers({"report": report, "verdict": verdict})
    schema = ProposalSchema([SchemaField("summary", "str"), SchemaField("next_action", "str")])

    def faithful(values_: dict[str, Any]) -> list[str]:
        problems: list[str] = []
        prose = " ".join(str(values_.get(k, "")) for k in ("summary", "next_action")).strip()
        if not prose:
            return ["the summary is empty"]
        missing = _quoted(prose, values)
        if missing:
            problems.append("numbers not found in the report: " + ", ".join(sorted(set(missing))))
        conflict = _verdict_conflict(prose, verdict)
        if conflict:
            problems.append(conflict)
        return problems

    proposal = propose_and_check(
        llm,
        f"REPORT:\n{_render(report)}\n\nVERDICT: {verdict or 'none'}",
        schema,
        [faithful],
        system=_SYSTEM,
        module=module,
    )
    return Summary(
        text=str(proposal.values.get("summary", "")),
        next_action=str(proposal.values.get("next_action", "")),
        accepted=proposal.accepted and bool(proposal.values.get("summary")),
        problems=proposal.problems,
        conversation_id=proposal.conversation_id,
    )


def _render(report: Any) -> str:
    """The report as compact JSON, so the model reads values and not a rendering."""
    import json

    try:
        return json.dumps(report, ensure_ascii=False, default=str, indent=1)[:20000]
    except (TypeError, ValueError):
        return str(report)[:20000]
