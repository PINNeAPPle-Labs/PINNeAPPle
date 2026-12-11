"""PINNeAPPle engineering agent: a request in words in, a validated report out, with every tool call logged.

    import pinneapple as pp
    run = pp.engineering_agent("a 12 mm steel wall with k = 200 W/mK, 300 degC inside, air at 25 degC outside "
                               "and h = 12 W/m2K", out_dir="runs/wall")
    print(run.summary())          # "APPROVED: 6 tool calls, 8/8 checks passed, 0.6 s"
    print(run.decision)           # APPROVED | REVIEW | REJECT, decided by the trust layer
    run.calls.lines()             # one line per tool call, with the decision it declared
    run.files                     # report.md, agent.json and calls.jsonl

The agent calls six typed tools — ``problem``, ``simulate``, ``train``, ``optimize``, ``validate``, ``report`` — each
one over an API the library already owns (:mod:`pinneapple_intent` for the study, the surrogate rung for the fit, the
closed form plus the solver for the design search, and
:class:`pinneapple_analysis.trust.trust_report.TrustReport` for the decision). The model, when one is used, plans the
steps; it never decides whether the result is good, and the report cannot be approved over a check that failed —
its decision is a computed property, not a field.

Three entry points, one machinery:

* :func:`run_agent` — the whole run, deterministic by default and with an optional language model for planning;
* :func:`pinneapple_agent.tools.engineering_registry` — the typed tool set, with the schema of every argument, for a
  caller that wants to drive the tools itself;
* ``python -m pinneapple_agent "<request>" --out runs/wall`` — the same from the shell.
"""
from __future__ import annotations

from .agent import (
    AGENT_RULES,
    AgentRun,
    DesignObjective,
    EngineeringPlanner,
    read_design,
    required_tools,
    run_agent,
)
from .log import CallLog, ToolCall, calls_from_evidence, calls_from_run
from .report import EngineeringReport
from .schema import Registry, Tool, ToolArgumentError, ToolSchema
from .tools import engineering_registry

__all__ = [
    # entry points
    "run_agent", "engineering_registry",
    # the run and its report
    "AgentRun", "EngineeringReport", "CallLog", "ToolCall",
    # tools and their schema
    "Registry", "Tool", "ToolSchema", "ToolArgumentError",
    # planning
    "EngineeringPlanner", "DesignObjective", "read_design", "required_tools", "AGENT_RULES",
    "calls_from_evidence", "calls_from_run",
]
