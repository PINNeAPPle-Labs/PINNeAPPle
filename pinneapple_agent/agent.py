"""The engineering agent: a request in words in, a validated report out, with every tool call logged.

One run is one sequence of calls over the typed tool set of :mod:`pinneapple_agent.tools` — the same six tools
whatever the physics:

    problem -> simulate -> [train] -> [optimize] -> validate -> report

The loop is :func:`pinneapple_autolab.core.act`, which already refuses a step whose tool or argument the toolbox does
not declare and records every call as evidence; this package adds the typed schema the call is checked against, the
decision each tool has to declare, and the log those decisions end up in. Two planners drive it, as everywhere else
in the library:

* :class:`EngineeringPlanner` — deterministic, no network, no model: the sequence above, with the optional steps
  decided from the request (``physics_ai`` for the surrogate, a design question for the search);
* :class:`~pinneapple_autolab.core.LLMStepPlanner` — a language model chooses each next step from the same toolbox,
  with ``required`` enforced afterwards: a plan that skips a required step produces a report that is not approved,
  because the report reads the log and the log says the step did not run.

The model never decides whether the result is good. That is :class:`pinneapple_analysis.trust.trust_report.TrustReport`,
built by the ``validate`` tool out of the study's own checks, and read — never overridden — by the report.

    from pinneapple_agent import run_agent
    res = run_agent("a 12 mm steel wall ... h = 12 W/m2K", out_dir="runs/wall")
    res.decision                  # APPROVED | REVIEW | REJECT
    res.calls.lines()             # one line per tool call, with the decision each one declared
    res.to_markdown()             # the report, every number of it one a tool returned
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

from pinneapple_autolab.core import Evidence, LLMStepPlanner, Step, Toolbox, act
from pinneapple_autolab.core import Tool as LabTool
from pinneapple_core.jsonable import to_jsonable
from pinneapple_design.intent.parse import find_quantities
from pinneapple_design.intent.spec import same_dimension, to_si
from pinneapple_intent import MODE_PHYSICS_AI, MODE_SIMULATION

from .log import CallLog, calls_from_run
from .report import EngineeringReport
from .schema import Registry
from .tools import engineering_registry

__all__ = ["run_agent", "AgentRun", "EngineeringPlanner", "DesignObjective", "read_design", "toolbox",
           "required_tools", "AGENT_RULES"]


def required_tools(mode: str, design: DesignObjective | None) -> tuple[str, ...]:
    """The tools this run commits to: skipping one of them is a blocker the report cannot talk its way out of."""
    out = ["problem", "simulate"]
    if mode == MODE_PHYSICS_AI:
        out.append("train")
    if design is not None:
        out.append("optimize")
    return tuple(out) + ("validate", "report")


# ================================================================================================ the design question
_THIN = ("thin", "thinner", "thinnest", "small", "smaller", "smallest", "short", "shorter", "shortest", "light",
         "lighter", "lightest", "minim", "least", "reduce", "lower", "cheapest", "cheaper")
_THICK = ("thick", "thicker", "thickest", "large", "larger", "largest", "long", "longer", "longest", "heavy",
          "heavier", "heaviest", "maxim", "increase", "highest")
_BELOW = ("at or below", "below", "under", "no hotter than", "at most", "no more than", "limit of", "not exceed",
          "not to exceed", "no greater than", "no higher than", "keep it", "stay below")
_ABOVE = ("at or above", "above", "over", "at least", "no colder than", "no less than", "no lower than")


@dataclass(frozen=True)
class DesignObjective:
    """A design question read from the request: which end of the allowed designs to report, and the limit.

    ``limit`` is kept with the unit it was written in; the arguments are only built once the study's family is known
    (:meth:`arguments`), because the limit has to be a quantity of the same dimension as what the study reports.
    """
    prefer: str = "smallest"
    limit: float | None = None
    limit_unit: str = ""
    limit_sense: str = "at_most"
    variable: str | None = None
    quote: str = ""

    def arguments(self, state: dict[str, Any]) -> dict[str, Any]:
        """The arguments for the optimize tool, with the limit converted to SI — or dropped, with the reason."""
        args: dict[str, Any] = {"prefer": self.prefer}
        if self.variable is not None:
            args["variable"] = self.variable
        family = state.get("_family")
        if self.limit is None:
            return args
        if family is None:
            raise ValueError("the design limit is there but the study was not compiled")
        if not same_dimension(self.limit_unit, family.qoi_unit):
            state.setdefault("notes", []).append(
                f"the limit {self.limit:g} {self.limit_unit} is not a {family.qoi_unit}: the search reports the "
                f"extreme {family.qoi} over the family's range instead of a limit")
            return args
        args["limit"] = float(to_si(self.limit, self.limit_unit))
        args["limit_sense"] = self.limit_sense
        return args

    def to_dict(self) -> dict[str, Any]:
        return {"prefer": self.prefer, "limit": self.limit, "limit_unit": self.limit_unit,
                "limit_sense": self.limit_sense, "variable": self.variable, "quote": self.quote}


def read_design(text: str) -> DesignObjective | None:
    """The design question in ``text``, or ``None`` when the request asks for a study and not for a design.

    The direction comes from a word ("thinnest", "largest"); the limit from a phrase ("at or below") followed by a
    number and a unit, read with the same quantity parser the study compiler uses. A request that names a direction
    but no limit is still a design question: it asks for the extreme quantity, and the tool says so.
    """
    # the parser closes a unit token at whitespace, so a "?" or a ";" after "60 degC" would hide the unit: the
    # punctuation becomes a space (one character for one, so every position the reader reports still lines up).
    scan = re.sub(r"[?!;]", " ", text or "")
    low = scan.lower()
    prefer = None
    for word in _THICK:
        if re.search(rf"\b{re.escape(word)}", low):
            prefer = "largest"
            break
    if prefer is None:
        for word in _THIN:
            if re.search(rf"\b{re.escape(word)}", low):
                prefer = "smallest"
                break
    if prefer is None:
        return None
    sense, phrase = "at_most", ""
    for candidate in _BELOW:
        found = re.search(re.escape(candidate), low)
        if found:
            phrase = found.group(0)
            break
    if not phrase:
        for candidate in _ABOVE:
            found = re.search(re.escape(candidate), low)
            if found:
                phrase, sense = found.group(0), "at_least"
                break
    limit, unit, quote = None, "", ""
    if phrase:
        start = low.index(phrase) + len(phrase)
        for mention in find_quantities(scan):
            if mention.start < start or mention.start - start > 40:
                continue
            if mention.unit:
                limit, unit = mention.value, mention.unit
                quote = scan[low.index(phrase):mention.end].strip()
                break
    word = next((w for w in _THIN + _THICK if re.search(rf"\b{re.escape(w)}", low)), "")
    return DesignObjective(prefer=prefer, limit=limit, limit_unit=unit, limit_sense=sense,
                           quote=quote or word)


# ================================================================================================ the toolbox
def _identity(out: dict[str, Any]) -> dict[str, Any]:
    """The evidence keeps the whole output, not a summary: the log has to show what the tool answered."""
    return out


def toolbox(registry: Registry | None = None) -> Toolbox:
    """The registry as the :class:`~pinneapple_autolab.core.Toolbox` the loop drives."""
    registry = registry or engineering_registry()
    tools = [LabTool(tool.name, tool, tool.schema.summary, {p.name: p.description for p in tool.schema.inputs},
                     _identity) for tool in registry.tools.values()]
    return Toolbox("pinneapple_agent", tools)


# ================================================================================================ the planner
AGENT_RULES = ("Call problem first, then simulate; train when the study asks for a surrogate, optimize when the "
               "request asks for a design. Call validate before report, and report last. Never state a number a tool "
               "did not return; never skip a required tool, because the report reads the log to decide.")


class EngineeringPlanner:
    """The deterministic planner: the same path every time, with the optional steps decided from the request.

    It reads only what the evidence reports — the problem's decision (ready, needs clarification, refused), the
    simulate decision — so it stops the ladder when there is nothing to run and reports why instead of running the
    next tool on a contract that cannot carry it.
    """

    name = "deterministic"

    def __init__(self, mode: str = MODE_SIMULATION, design: DesignObjective | None = None):
        self.mode, self.design = mode, design

    def next(self, mission: str, toolbox: Toolbox, state: dict[str, Any], evidence: list[Evidence]) -> Step | None:
        seen = {e.tool for e in evidence}
        done = {e.tool: e for e in evidence if e.ok}
        if "report" in done:
            return None
        if "problem" not in seen:
            return Step("problem", {}, "read the request into a typed contract before anything runs")
        problem = done.get("problem")
        if problem is None:
            return Step("report", {}, "the request could not be compiled: report what failed")
        if problem.summary.get("decision") != "ready":
            return Step("report", {}, "the request is not ready to run: report what it still needs")
        if "simulate" not in seen:
            return Step("simulate", {}, "solve the ladder and let the rungs' own checks speak")
        if "simulate" not in done:
            return Step("report", {}, "the solver did not run: report what happened")
        if self.mode == MODE_PHYSICS_AI and "train" not in seen:
            return Step("train", {}, "the study asks for physics AI: score a surrogate on held-out designs")
        if self.design is not None and "optimize" not in seen:
            return Step("optimize", self.design.arguments(state),
                        f"the request asks for a design ({self.design.quote or self.design.prefer})")
        if "validate" not in seen:
            return Step("validate", {}, "decide, from the checks the run produced")
        return Step("report", {}, "deliver the report the log supports")


# ================================================================================================ the run
@dataclass
class AgentRun:
    """What one run produced: the plan, the calls, the report, and where the files are."""
    intent: str
    mode: str = MODE_SIMULATION
    plan: dict[str, Any] = field(default_factory=dict)
    calls: CallLog = field(default_factory=CallLog)
    report: EngineeringReport | None = None
    out_dir: str = ""
    wall_s: float = 0.0
    planner: str = ""
    design: DesignObjective | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def decision(self) -> str:
        return "REVIEW" if self.report is None else self.report.decision

    @property
    def approved(self) -> bool:
        return self.report is not None and self.report.approved

    @property
    def blockers(self) -> list[str]:
        return ["the report step did not run, so nothing was delivered"] if self.report is None else \
            list(self.report.blockers)

    def summary(self) -> str:
        checks = [] if self.report is None else self.report.checks
        passed = sum(1 for c in checks if c.get("status") == "supports")
        return (f"{self.decision}: {len(self.calls)} tool calls, {passed}/{len(checks)} checks passed, "
                f"{self.wall_s:.1f} s")

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable({
            "schema": "pinneapple.agent.run/1", "intent": self.intent, "mode": self.mode, "planner": self.planner,
            "decision": self.decision, "approved": self.approved, "blockers": self.blockers,
            "plan": self.plan, "design": None if self.design is None else self.design.to_dict(),
            "notes": list(self.notes), "out_dir": self.out_dir, "wall_s": self.wall_s,
            "report": None if self.report is None else self.report.to_dict(),
            "calls": [c.to_dict() for c in self.calls],
        }, digits=6)

    def to_markdown(self) -> str:
        if self.report is None:
            return "\n".join([f"# Engineering study: {self.decision}", "",
                              f"> {self.intent}", ""] + [f"- {b}" for b in self.blockers] + [""])
        return self.report.to_markdown()

    def write(self, out_dir: str | None = None) -> dict[str, str]:
        """Write the report, the call log and the machine-readable run into ``out_dir``."""
        target = out_dir or self.out_dir or "agent_run"
        os.makedirs(target, exist_ok=True)
        files = self.report.write(target) if self.report is not None else {}
        files["calls"] = self.calls.write(os.path.join(target, "calls.jsonl"))
        path = os.path.join(target, "agent.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2)
        files["agent"] = path
        self.out_dir = target
        return files


def run_agent(text: str, *, out_dir: str | None = None, mode: str = MODE_SIMULATION,
              answers: dict[str, Any] | None = None, design: DesignObjective | bool | None = None,
              planner: Any = None, provider: str | None = None, model: str | None = None,
              llm: Any = None, max_steps: int = 24,
              log: Any = None) -> AgentRun:
    """Run one engineering request end to end and return the :class:`AgentRun`.

    ``mode`` is ``simulation`` (the solver ladder) or ``physics_ai`` (adds the surrogate). ``design`` is ``None`` to
    run a study, ``True`` to read the design question out of ``text``, or a :class:`DesignObjective`. ``planner``
    overrides the deterministic one; ``provider`` or ``llm`` switch to the language model as
    :func:`pinneapple_autolab.agent.run_agent` does, with the same tools and refusals.

    The report's decision is computed, never written: the trust layer decides, and a run that skipped a required
    tool, failed a step, or quotes a number no tool returned is reported as ``REVIEW``.
    """
    started = time.perf_counter()
    if design is True or design == "auto":
        design = read_design(text)
    objective = design if isinstance(design, DesignObjective) else None
    notes: list[str] = []
    if objective is None and design not in (None, False):
        notes.append("no design question was read from the request: the optimize step was not planned")
    required = required_tools(mode, objective)
    registry = engineering_registry()
    state: dict[str, Any] = {"intent": text, "mode": mode, "answers": dict(answers or {}),
                             "out_dir": out_dir or "", "required": required, "notes": notes}
    box = toolbox(registry)
    chosen = planner
    if chosen is None:
        chosen = (LLMStepPlanner(provider=provider or "anthropic", model=model, llm=llm,
                                 rules=f"{AGENT_RULES} Required steps: {', '.join(required)}.")
                  if (provider or llm) else EngineeringPlanner(mode, objective))
    say = log or (lambda message: None)
    ran = act(text, box, chosen, state=state, max_steps=max_steps, log=say)
    state["_wall_s"] = time.perf_counter() - started
    calls = CallLog(calls_from_run(ran), intent=text)
    report = state.get("_report")
    if report is None:
        notes.append("the report step did not run: no report was delivered")
        report = _fallback_report(state, calls)
    result = AgentRun(intent=text, mode=mode, plan=ran.plan.to_dict(), calls=calls, report=report,
                      out_dir=out_dir or "", wall_s=time.perf_counter() - started,
                      planner=getattr(chosen, "name", "planner"), design=objective, notes=notes)
    if out_dir:
        result.write(out_dir)
    return result


def _fallback_report(state: dict[str, Any], calls: CallLog) -> EngineeringReport:
    """A report for a run that stopped before its report step: the same object, so the same rules apply."""
    contract = state.get("_contract")
    family = state.get("_family")
    run = state.get("_sim")
    return EngineeringReport(
        intent=state.get("intent", ""), contract_id="" if contract is None else contract.id,
        family="" if contract is None else contract.family, mode="" if contract is None else contract.mode,
        title="" if family is None else family.title,
        qoi={} if (family is None or run is None or run.qoi is None) else
            {"name": family.qoi, "label": family.qoi_label, "unit": family.qoi_unit, "value": run.qoi},
        calls=tuple(calls.calls), validation=state.get("_trust"),
        required=tuple(state.get("required") or ()),
        assumptions=() if contract is None else contract.assumptions,
        limitations=() if contract is None else contract.limitations,
        references=() if contract is None else contract.references,
        optimization=state.get("_opt"), surrogate=state.get("_train"),
        notes=tuple(state.get("notes") or []), wall_s=float(state.get("_wall_s") or 0.0))
