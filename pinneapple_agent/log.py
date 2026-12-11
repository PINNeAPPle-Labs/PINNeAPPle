"""The call log: one record per tool call, with its inputs, its output and the decision it declared.

A run of this agent is only as good as what it can show, so every call is kept as a :class:`ToolCall` — the step
number, the tool, the arguments it received (already checked against the schema), why the planner asked for it, the
whole output, the decision the tool declared, the wall time, and the error when it failed. The log is written as
``calls.jsonl`` (one JSON object per line) next to the report, so a reader can replay the sequence of decisions
without re-running anything, and a test can assert on it without parsing prose.

    from pinneapple_agent.log import CallLog, calls_from_run
    log = calls_from_run(agent_run)                  # pinneapple_autolab.core.Run -> CallLog
    print(log.lines())                               # the run, one line per call
    log.write("runs/wall/calls.jsonl")
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

from pinneapple_core.jsonable import to_jsonable

# The word a call reports when it did not run or did not reach its own verdict: the log never leaves the decision
# empty, because an empty decision reads as an approval to anyone scanning the file.
FAILED = "failed"
NOT_RUN = "not_run"


@dataclass(frozen=True)
class ToolCall:
    """One call: what was asked, what came back, and what the tool decided about it."""
    step: int
    tool: str
    inputs: dict[str, Any] = field(default_factory=dict)
    why: str = ""
    output: dict[str, Any] = field(default_factory=dict)
    ok: bool = True
    error: str = ""
    seconds: float = 0.0

    @property
    def decision(self) -> str:
        """The verdict the tool declared, or :data:`FAILED` when the call did not finish."""
        if not self.ok:
            return FAILED
        return str(self.output.get("decision") or NOT_RUN)

    @property
    def checks(self) -> list[dict[str, Any]]:
        out = self.output.get("checks")
        return [c for c in out if isinstance(c, dict)] if isinstance(out, list) else []

    def to_dict(self) -> dict[str, Any]:
        # the time is recorded at the precision every document prints it at, so the number in the report is the
        # number in the log and not a rounding of it (auditing against a rounded copy is a coin toss).
        return {"step": self.step, "tool": self.tool, "inputs": to_jsonable(self.inputs, digits=6),
                "why": self.why, "ok": self.ok, "decision": self.decision, "error": self.error,
                "seconds": round(self.seconds, 2), "output": to_jsonable(self.output, digits=6)}

    def line(self) -> str:
        status = "ok" if self.ok else "FAILED"
        detail = f" — {self.error}" if self.error else ""
        return (f"[{self.step + 1}] {self.tool} {status} {self.seconds:.2f} s: {self.decision}{detail}")


def calls_from_evidence(evidence: Any) -> list[ToolCall]:
    """The evidence records of a run as :class:`ToolCall` records, in order.

    The evidence already carries the arguments, the summary and the failure; the output is the tool's own answer,
    kept whole by the toolbox (``summary`` is the identity for these tools), so the decision in the log is the one the
    tool declared and not one reconstructed here.
    """
    calls: list[ToolCall] = []
    for e in evidence or ():
        output = e.summary if isinstance(e.summary, dict) else {}
        calls.append(ToolCall(step=int(e.step), tool=str(e.tool), inputs=dict(e.args or {}), why=str(e.why or ""),
                              output=output, ok=bool(e.ok), error=str(e.error or ""), seconds=float(e.seconds or 0.0)))
    return calls


def calls_from_run(run: Any) -> list[ToolCall]:
    """The :class:`~pinneapple_autolab.core.Run`'s evidence as :class:`ToolCall` records."""
    return calls_from_evidence(getattr(run, "evidence", ()) or ())


class CallLog:
    """The ordered calls of one run, with what the report and a reader need from them."""

    def __init__(self, calls: list[ToolCall] | None = None, intent: str = ""):
        self.calls: list[ToolCall] = list(calls or [])
        self.intent = intent

    def add(self, call: ToolCall) -> CallLog:
        self.calls.append(call)
        return self

    def __iter__(self):
        return iter(self.calls)

    def __len__(self) -> int:
        return len(self.calls)

    def of(self, tool: str) -> list[ToolCall]:
        return [c for c in self.calls if c.tool == tool]

    def ran(self) -> tuple[str, ...]:
        """The tools that ran and answered (the order the report reads as the run's sequence)."""
        return tuple(c.tool for c in self.calls if c.ok)

    def failed(self) -> list[ToolCall]:
        return [c for c in self.calls if not c.ok]

    def decisions(self) -> dict[str, str]:
        """The last decision each tool reported — what the report cites next to every step."""
        out: dict[str, str] = {}
        for c in self.calls:
            out[c.tool] = c.decision
        return out

    def lines(self) -> list[str]:
        return [c.line() for c in self.calls]

    def to_dict(self) -> dict[str, Any]:
        return {"intent": self.intent, "calls": [c.to_dict() for c in self.calls]}

    def write(self, path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            for call in self.calls:
                handle.write(json.dumps(call.to_dict(), sort_keys=False) + "\n")
        return path

    def to_markdown(self) -> str:
        """The log as a table: one row per call, with its inputs, its decision and its time."""
        lines = ["| step | tool | inputs | decision | time |", "|---|---|---|---|---|"]
        for c in self.calls:
            given = ", ".join(f"{k}={_short(v)}" for k, v in c.inputs.items()) or "—"
            decision = c.decision if c.ok else f"**{c.decision}** — {c.error}"
            lines.append(f"| {c.step + 1} | `{c.tool}` | {given} | {decision} | {c.seconds:.2f} s |")
        return "\n".join(lines)


def _short(value: Any, limit: int = 40) -> str:
    text = str(to_jsonable(value, digits=4))
    return text if len(text) <= limit else text[: limit - 1] + "…"


__all__ = ["ToolCall", "CallLog", "calls_from_evidence", "calls_from_run", "FAILED", "NOT_RUN"]
