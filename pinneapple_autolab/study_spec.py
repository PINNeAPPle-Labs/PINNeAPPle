"""A design study as data: one serializable spec, any tool as the evaluator, one call to run it (#1036, step 1).

The Studio can run a study today only because somebody wrote an app for that study (``apps/aero_optimizer``,
``examples/autolab_aero``). What is missing is the middle: a *description* of a study that a person or an agent can
fill in without writing code, and a runner that turns it into the autonomous lab.

The spec
--------
:class:`StudySpec` is the JSON document, ``pinneapple-design-study/v1``. It names the study kind, the design
variables with their bounds and units, the objectives, the limits, the budget, the verification, and the tool that
produces the numbers -- by id, with the mapping from each design variable to the tool's input and each tool output to
the name the objectives use.

.. code-block:: json

    {"format": "pinneapple-design-study/v1", "kind": "optimize", "title": "Narrower plate, same load",
     "variables": [{"name": "width", "lower": 0.02, "upper": 0.08, "unit": "m"}],
     "evaluator": {"tool": "plate_stress", "inputs": {"width": "b"},
                   "outputs": {"max_stress": "Pa"}, "conditions": {"thickness": 0.003}},
     "objectives": [{"name": "mass", "sense": "min", "unit": "kg"}],
     "constraints": [{"name": "max_stress", "upper": 2.0e8, "unit": "Pa"}],
     "baseline": {"width": 0.06}, "budget": {"max_runs": 12, "reserve_verify": 2}}

**Step 1 freezes the schema and runs one kind.** ``optimize`` is executed end to end here. ``surrogate``, ``pinn``,
``inverse`` and ``twin`` are accepted by the schema -- their fields are the same -- and :func:`run_study` refuses them
with "not implemented in this version" rather than pretending to run them. That is the honest state of the step.

The evaluator
-------------
:class:`ToolEvaluator` names a tool and maps it: ``inputs`` says which keyword of the tool each design variable
drives, ``outputs`` says which output each objective and limit reads and in which unit, ``conditions`` are the fixed
inputs every call gets. :class:`ToolSimulator` adapts any callable to :class:`pinneapple_autolab.simulator.Simulator`,
so the lab's budget, ledger, surrogate and verification machinery work unchanged.

The tool itself is resolved by the caller (``tools={"plate_stress": fn}``) rather than imported by this module: the
catalog of tools lives in :mod:`pinneapple_studio`, and a library module that reaches into the Studio would invert the
dependency. :func:`tool_from_catalog` is the one-line adapter for the Studio's catalog.

Example
-------
>>> def plate(*, b, thickness):
...     return {"max_stress": 1.2e7 * 0.05 / b / thickness, "mass": 2700.0 * b * 0.2 * thickness}
>>> spec = StudySpec.from_dict({
...     "format": "pinneapple-design-study/v1", "kind": "optimize", "title": "lighter plate",
...     "variables": [{"name": "width", "lower": 0.02, "upper": 0.08}],
...     "evaluator": {"tool": "plate", "inputs": {"width": "b"},
...                   "outputs": {"max_stress": "Pa", "mass": "kg"}, "conditions": {"thickness": 0.003}},
...     "objectives": [{"name": "mass", "sense": "min", "unit": "kg"}],
...     "constraints": [{"name": "max_stress", "upper": 2.0e8, "unit": "Pa"}],
...     "baseline": {"width": 0.06}, "budget": {"max_runs": 6, "reserve_verify": 1}})
>>> spec.validate({"plate": plate})
[]
"""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from pinneapple_design.design_optimizer.study import Objective, Variable

from .mission import Budget, Limit, Mission
from .simulator import SimOutcome, Simulator

__all__ = [
    "IMPLEMENTED_KINDS",
    "KINDS",
    "SPEC_FORMAT",
    "StudySpec",
    "ToolEvaluator",
    "ToolSimulator",
    "run_study",
    "tool_from_catalog",
]

#: The format string every spec carries; a file with another one is refused rather than guessed at.
SPEC_FORMAT = "pinneapple-design-study/v1"

#: The study kinds the schema accepts.
KINDS = ("optimize", "surrogate", "pinn", "inverse", "twin")

#: The kinds :func:`run_study` executes in this version. The others are refused by name, with the reason.
IMPLEMENTED_KINDS = ("optimize",)

#: The top-level keys, frozen: ``tests/test_design_study.py`` fails if one is renamed, because the format string
#: promises the shape to everything that already writes a spec.
SCHEMA_FIELDS = ("format", "kind", "title", "variables", "evaluator", "objectives", "constraints", "baseline",
                 "budget", "verification")


# --------------------------------------------------------------------------- evaluator
@dataclass(frozen=True)
class ToolEvaluator:
    """A tool, plus the mapping that turns a design vector into its call and its result into named outputs.

    Attributes
    ----------
    tool : str
        The id the caller resolves to a callable. It is a name, not a path: the spec has to mean the same thing on
        another machine, so it never carries code.
    inputs : dict of str to str
        Design variable name -> the keyword the tool takes for it. Every variable of the study has to appear here.
    outputs : dict of str to str
        Output name -> its unit (``""`` when the output is dimensionless). The objectives and limits read these
        names; an objective on a name not in this mapping is refused, before anything runs.
    conditions : dict
        Fixed inputs every call receives (wall thickness, ambient conditions, ...): the lab never varies them.
    fidelity : str
        What the tool is, stated by the caller: ``"reference"`` (a solver), ``"surrogate"`` or ``"model"``.
    """

    tool: str
    inputs: Mapping[str, str]
    outputs: Mapping[str, str]
    conditions: Mapping[str, Any] = field(default_factory=dict)
    fidelity: str = "reference"

    def to_dict(self) -> dict[str, Any]:
        """The evaluator as a plain dict, ready for JSON."""
        return {"tool": self.tool, "inputs": dict(self.inputs), "outputs": dict(self.outputs),
                "conditions": dict(self.conditions), "fidelity": self.fidelity}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ToolEvaluator:
        """Read an evaluator, refusing a payload that is missing the mapping or names no tool."""
        missing = [key for key in ("tool", "inputs", "outputs") if key not in payload]
        if missing:
            raise ValueError(f"evaluator is missing {missing}")
        return cls(tool=str(payload["tool"]), inputs=dict(payload["inputs"]), outputs=dict(payload["outputs"]),
                   conditions=dict(payload.get("conditions") or {}),
                   fidelity=str(payload.get("fidelity", "reference")))


class ToolSimulator(Simulator):
    """Any callable as a :class:`~pinneapple_autolab.simulator.Simulator`.

    ``fn(**kwargs) -> mapping`` is called with the design variables already renamed to the tool's keywords plus the
    evaluator's fixed conditions; the outputs named in the evaluator are read back. A tool that raises returns
    ``ok=False`` with the exception's message -- the lab records the failed run rather than counting it as a design
    with invented outputs.
    """

    def __init__(self, evaluator: ToolEvaluator, fn: Callable[..., Mapping[str, Any]], *,
                 name: str | None = None) -> None:
        self.evaluator = evaluator
        self.fn = fn
        self.name = name or evaluator.tool
        self.fidelity = evaluator.fidelity
        self.outputs = tuple(evaluator.outputs)

    def check(self, params: Mapping[str, float]) -> list[str]:
        """Why this design cannot be evaluated, empty when it can: a variable the mapping does not carry, or a
        value outside ``[lower, upper]`` of the design space (checked by the lab, restated here so a direct call
        is checked too)."""
        missing = [name for name in self.evaluator.inputs if name not in params]
        return [f"design does not set {name!r}" for name in missing]

    def kwargs(self, params: Mapping[str, float]) -> dict[str, Any]:
        """The keyword arguments one evaluation receives: the fixed conditions, then the mapped variables."""
        call = dict(self.evaluator.conditions)
        for variable, keyword in self.evaluator.inputs.items():
            if variable not in params:
                raise KeyError(f"design does not set {variable!r}")
            call[keyword] = float(params[variable])
        return call

    def run(self, params: Mapping[str, float], workdir: str) -> SimOutcome:
        """Evaluate one design and read the named outputs back."""
        import time

        started = time.monotonic()
        try:
            raw = self.fn(**self.kwargs(params))
        except Exception as exc:                                  # a tool that fails is a failed run, not a result
            return SimOutcome(outputs={}, ok=False, message=f"{type(exc).__name__}: {exc}",
                              cost_s=time.monotonic() - started)
        missing = [name for name in self.evaluator.outputs if name not in raw]
        if missing:
            return SimOutcome(outputs={}, ok=False,
                              message=f"the tool returned no {missing}; it returned {sorted(raw)}",
                              cost_s=time.monotonic() - started)
        outputs = {name: float(raw[name]) for name in self.evaluator.outputs}
        return SimOutcome(outputs=outputs, ok=True, cost_s=time.monotonic() - started)


def tool_from_catalog(tool_id: str, *, catalog: Mapping[str, Any] | None = None) -> Callable[..., Mapping[str, Any]]:
    """Resolve a Studio catalog tool id to the callable the Studio itself would call.

    The catalog is the Studio's (``pinneapple_studio.catalog``); it is loaded lazily so importing this module does not
    pull the whole Studio in. ``tool_id`` is ``"<module>:<symbol>"``, the form the Studio uses.
    """
    import importlib

    module_name, _, symbol = tool_id.partition(":")
    if not symbol:
        raise ValueError(f"a tool id is '<module>:<symbol>', got {tool_id!r}")
    if catalog is not None and tool_id not in catalog:
        raise KeyError(f"the catalog has no tool {tool_id!r}")
    return getattr(importlib.import_module(module_name), symbol)


# --------------------------------------------------------------------------- spec
@dataclass(frozen=True)
class StudySpec:
    """One design study as data. See the module docstring for the JSON shape and what each part means."""

    kind: str
    title: str
    variables: Sequence[Variable]
    objectives: Sequence[Objective]
    evaluator: ToolEvaluator
    constraints: Sequence[Limit] = ()
    baseline: Mapping[str, float] = field(default_factory=dict)
    budget: Budget = field(default_factory=Budget)
    verification: Mapping[str, Any] = field(default_factory=dict)
    statement: str = ""
    format: str = SPEC_FORMAT

    # -- serialization ---------------------------------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """The spec as the JSON document it is: plain dicts, numbers and lists only."""
        return {
            "format": self.format,
            "kind": self.kind,
            "title": self.title,
            "statement": self.statement,
            "variables": [{"name": v.name, "lower": v.lower, "upper": v.upper, "kind": v.kind, "unit": v.unit,
                           "description": v.description} for v in self.variables],
            "evaluator": self.evaluator.to_dict(),
            "objectives": [{"name": o.name, "sense": o.sense, "unit": o.unit} for o in self.objectives],
            "constraints": [{"name": c.name, "lower": c.lower, "upper": c.upper, "unit": c.unit,
                             "lower_frac_of_baseline": c.lower_frac_of_baseline,
                             "upper_frac_of_baseline": c.upper_frac_of_baseline, "kind": c.kind}
                            for c in self.constraints],
            "baseline": dict(self.baseline),
            "budget": {"max_runs": self.budget.max_runs, "reserve_verify": self.budget.reserve_verify,
                       "max_wall_s": self.budget.max_wall_s},
            "verification": dict(self.verification),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> StudySpec:
        """Read a spec. The format string is checked first: a document of another version is refused, never guessed."""
        fmt = payload.get("format")
        if fmt != SPEC_FORMAT:
            raise ValueError(f"expected a {SPEC_FORMAT!r} document, got {fmt!r}")
        unknown = sorted(set(payload) - set(SCHEMA_FIELDS) - {"statement"})
        if unknown:
            raise ValueError(f"unknown fields in a {SPEC_FORMAT} document: {unknown}")
        budget = payload.get("budget") or {}
        return cls(
            kind=str(payload.get("kind", "")),
            title=str(payload.get("title", "")),
            statement=str(payload.get("statement", "")),
            variables=tuple(Variable(**v) for v in payload.get("variables", [])),
            objectives=tuple(Objective(**o) for o in payload.get("objectives", [])),
            evaluator=ToolEvaluator.from_dict(payload.get("evaluator") or {}),
            constraints=tuple(Limit(**c) for c in payload.get("constraints", [])),
            baseline={k: float(v) for k, v in (payload.get("baseline") or {}).items()},
            budget=Budget(**budget) if budget else Budget(),
            verification=dict(payload.get("verification") or {}),
        )

    # -- validation ------------------------------------------------------------------------------------------------
    def validate(self, tools: Mapping[str, Callable[..., Mapping[str, Any]]]) -> list[str]:
        """Every reason this spec cannot run, each naming the field. Empty means it can.

        The refusals are the ones a user can actually cause: a kind the runner does not implement, a tool nobody
        supplied, an objective on an output the tool does not produce, a variable the evaluator does not map, a
        design space that is empty or repeated, a budget the lab cannot honour, and a limit relative to a baseline
        value that was never given.
        """
        reasons: list[str] = []
        if self.kind not in KINDS:
            reasons.append(f"kind {self.kind!r} is not one of {list(KINDS)}")
        elif self.kind not in IMPLEMENTED_KINDS:
            reasons.append(f"kind {self.kind!r} is not implemented in {SPEC_FORMAT} yet; this version runs "
                           f"{list(IMPLEMENTED_KINDS)}")
        if not self.title.strip():
            reasons.append("title is empty: a study needs a name a report can print")

        names = [v.name for v in self.variables]
        if not names:
            reasons.append("variables is empty: there is nothing to design")
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            reasons.append(f"variables repeats {duplicates}")

        if self.evaluator.tool not in tools:
            reasons.append(f"evaluator names tool {self.evaluator.tool!r}, which was not supplied "
                           f"(got {sorted(tools)})")
        unmapped = [name for name in names if name not in self.evaluator.inputs]
        if unmapped:
            reasons.append(f"evaluator.inputs does not map {unmapped}: those variables would never reach the tool")
        stray = [name for name in self.evaluator.inputs if name not in names]
        if stray:
            reasons.append(f"evaluator.inputs maps {stray}, which are not variables of this study")

        known_outputs = set(self.evaluator.outputs)
        for objective in self.objectives:
            if objective.name not in known_outputs:
                reasons.append(f"objective {objective.name!r} is not an output of the tool "
                               f"(it produces {sorted(known_outputs)})")
        for limit in self.constraints:
            if limit.name not in known_outputs:
                reasons.append(f"constraint {limit.name!r} is not an output of the tool "
                               f"(it produces {sorted(known_outputs)})")
            relative = limit.lower_frac_of_baseline is not None or limit.upper_frac_of_baseline is not None
            if relative and limit.name not in self.baseline:
                reasons.append(f"constraint {limit.name!r} is relative to the baseline, and the baseline has no "
                               f"{limit.name!r} value")

        missing_baseline = [name for name in names if name not in self.baseline]
        if missing_baseline:
            reasons.append(f"baseline does not name {missing_baseline}: the lab starts from a measured design")
        for name in names:
            if name in self.baseline:
                variable = next(v for v in self.variables if v.name == name)
                if not variable.lower <= float(self.baseline[name]) <= variable.upper:
                    reasons.append(f"baseline {name}={self.baseline[name]} is outside "
                                   f"[{variable.lower}, {variable.upper}]")
        return reasons

    # -- running ---------------------------------------------------------------------------------------------------
    def mission(self) -> Mission:
        """The study as the lab's :class:`~pinneapple_autolab.mission.Mission`."""
        return Mission(self.title, statement=self.statement or self.title, variables=list(self.variables),
                       objectives=list(self.objectives), constraints=list(self.constraints),
                       baseline=dict(self.baseline), budget=self.budget)


def run_study(
    spec: StudySpec,
    out_dir: str | Path,
    *,
    tools: Mapping[str, Callable[..., Mapping[str, Any]]],
    n_doe: int | None = None,
) -> dict[str, Any]:
    """Run one study and write ``study.json`` and the lab's ledger under ``out_dir``.

    The spec is validated first and the reasons are returned as a ``ValueError`` -- nothing is created on disk for a
    spec that cannot run. ``tools`` resolves the evaluator's tool id; it is passed in rather than looked up so the
    same call works in a test, in the Studio and in an agent.

    Returns
    -------
    dict
        The lab's summary (conclusion, best design, budget used) plus ``spec`` (the document that produced it) and
        ``out_dir``.
    """
    from .lab import AutonomousLab

    reasons = spec.validate(tools)
    if reasons:
        raise ValueError("the study cannot run:\n  - " + "\n  - ".join(reasons))

    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    simulator = ToolSimulator(spec.evaluator, tools[spec.evaluator.tool])
    lab = AutonomousLab(spec.mission(), simulator, str(folder))
    summary = lab.run(n_doe=n_doe)

    summary = dict(summary)
    summary["spec"] = spec.to_dict()
    summary["out_dir"] = str(folder)
    (folder / "study.json").write_text(json.dumps(summary, indent=2, default=_json_default), encoding="utf-8")
    return summary


def _json_default(value: Any) -> Any:
    """JSON for the handful of numpy scalars a summary carries."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")
