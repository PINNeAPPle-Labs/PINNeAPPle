"""The typed tool surface: every call an engineering agent may make, with the type of each argument and the verdict
the call has to declare.

A :class:`ToolSchema` is what the agent is shown and what the call is checked against: the tool's name, what it
does, one :class:`Param` per argument (its kind, its unit, its closed set of values, whether it is required), what it
returns, which earlier tools it depends on and what the trust layer does with its result. A :class:`Registry` holds
the tools of one run and refuses, before anything runs, a call to a tool that does not exist, an argument the tool
does not take, an argument of the wrong type, a missing required argument, or a step whose prerequisite has not run.

The same schema is the JSON Schema a language model can be given (:meth:`ToolSchema.json_schema`) and the check the
deterministic planner is held to, because a plan the model wrote and a plan the code wrote are the same plan.

    box = Registry([problem_tool, simulate_tool, ...])
    box.check("simulate", {"rungs": ("analytic",)})     # None: the call is admissible
    box.check("simulate", {"rung": ("analytic",)})      # "simulate: unknown argument ['rung']"
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

# The kinds an argument can have. Narrow on purpose: a tool that takes an engineering number, a name, a flag or a
# record does not need anything else, and the check is only worth something if it can fail.
TEXT, NUMBER, INTEGER, CHOICE, FLAG, RECORD = "text", "number", "integer", "choice", "flag", "record"
KINDS = (TEXT, NUMBER, INTEGER, CHOICE, FLAG, RECORD)


class ToolArgumentError(ValueError):
    """An argument the tool cannot accept: unknown name, wrong type, missing, or outside its closed set."""


@dataclass(frozen=True)
class Param:
    """One argument of a tool, typed.

    ``unit`` is the SI unit a number is given in (the schema says it, so neither the model nor the reader has to
    guess); ``choices`` closes a :data:`CHOICE`; ``default`` is used only when the caller left the argument out and
    ``required`` is false.
    """
    name: str
    kind: str
    description: str
    unit: str = ""
    required: bool = False
    choices: tuple[str, ...] = ()
    default: Any = None

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"{self.name}: unknown kind {self.kind!r} (use {list(KINDS)})")
        if self.kind == CHOICE and not self.choices:
            raise ValueError(f"{self.name}: a choice needs its closed set of values")
        if self.required and self.default is not None:
            raise ValueError(f"{self.name}: a required argument cannot also carry a default")

    def check(self, value: Any) -> Any:
        """The value as the tool should receive it, or :class:`ToolArgumentError`."""
        if self.kind == FLAG:
            if not isinstance(value, bool):
                raise ToolArgumentError(f"{self.name}: expected true or false, got {value!r}")
            return value
        if self.kind in (NUMBER, INTEGER):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ToolArgumentError(f"{self.name}: expected a number{' (integer)' if self.kind == INTEGER else ''}"
                                        f"{f' in {self.unit}' if self.unit else ''}, got {value!r}")
            if self.kind == INTEGER:
                if int(value) != value:
                    raise ToolArgumentError(f"{self.name}: expected a whole number, got {value!r}")
                return int(value)
            return float(value)
        if self.kind == CHOICE:
            if value not in self.choices:
                raise ToolArgumentError(f"{self.name}: {value!r} is not one of {list(self.choices)}")
            return value
        if self.kind == TEXT:
            if not isinstance(value, str):
                raise ToolArgumentError(f"{self.name}: expected text, got {value!r}")
            return value
        if not isinstance(value, dict):
            raise ToolArgumentError(f"{self.name}: expected an object, got {value!r}")
        return dict(value)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": self.kind, "description": self.description}
        if self.unit:
            out["unit"] = self.unit
        if self.choices:
            out["choices"] = list(self.choices)
        if self.required:
            out["required"] = True
        if self.default is not None:
            out["default"] = self.default
        return out

    def json_schema(self) -> dict[str, Any]:
        """The property as JSON Schema, for a prompt or a form."""
        kind = {NUMBER: "number", INTEGER: "integer", TEXT: "string", CHOICE: "string", FLAG: "boolean",
                RECORD: "object"}[self.kind]
        out: dict[str, Any] = {"type": kind, "description": self.description}
        if self.choices:
            out["enum"] = list(self.choices)
        if self.unit:
            out["unit"] = self.unit
        if self.default is not None:
            out["default"] = self.default
        return out


@dataclass(frozen=True)
class ToolSchema:
    """What one tool is, what it takes, what it returns and what the trust layer does with it.

    ``trust`` names the object the tool's verdict is read from, so the report can point at the layer that decided
    instead of at the prose: ``pinneapple_intent``'s ladder for ``simulate``, the library ``TrustReport`` for
    ``validate``. ``requires`` is the order the plan is held to (a step whose prerequisite has not run is refused,
    not skipped).
    """
    name: str
    title: str
    summary: str
    inputs: tuple[Param, ...] = ()
    returns: dict[str, str] = field(default_factory=dict)
    requires: tuple[str, ...] = ()
    trust: str = ""

    def param(self, name: str) -> Param:
        for p in self.inputs:
            if p.name == name:
                return p
        raise KeyError(name)

    def coerce(self, args: dict[str, Any]) -> dict[str, Any]:
        """The arguments, checked against the schema: unknown names refused, missing required ones refused, every
        value coerced to its kind, defaults filled in."""
        unknown = sorted(set(args) - {p.name for p in self.inputs})
        if unknown:
            raise ToolArgumentError(f"{self.name}: unknown argument(s) {unknown}; it takes "
                                    f"{[p.name for p in self.inputs] or 'no arguments'}")
        out: dict[str, Any] = {}
        for p in self.inputs:
            if p.name in args:
                out[p.name] = p.check(args[p.name])
            elif p.required:
                raise ToolArgumentError(f"{self.name}: {p.name} is required ({p.description})")
            elif p.default is not None:
                out[p.name] = p.default
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "title": self.title, "summary": self.summary,
                "inputs": {p.name: p.to_dict() for p in self.inputs}, "returns": dict(self.returns),
                "requires": list(self.requires), "trust": self.trust}

    def json_schema(self) -> dict[str, Any]:
        return {"type": "object", "properties": {p.name: p.json_schema() for p in self.inputs},
                "required": [p.name for p in self.inputs if p.required], "additionalProperties": False}


@dataclass
class Tool:
    """A schema and the call behind it. The call must answer with a ``decision``: a tool that cannot say what it
    concluded is not a tool the agent may drive, and the failure is raised rather than logged as a silent success."""
    schema: ToolSchema
    fn: Callable[..., dict[str, Any]]

    @property
    def name(self) -> str:
        return self.schema.name

    def __call__(self, state: dict[str, Any], **args: Any) -> dict[str, Any]:
        ran = tuple(state.get("_ran") or ())
        missing = [r for r in self.schema.requires if r not in ran]
        if missing:
            raise ToolArgumentError(f"{self.name}: it needs {missing} to have run first")
        out = self.fn(state, **args) or {}
        if not isinstance(out, dict):
            raise TypeError(f"{self.name}: a tool must return an object, got {type(out).__name__}")
        if not out.get("decision"):
            raise ValueError(f"{self.name}: every tool must declare its decision; the call returned none")
        state["_ran"] = ran + (self.name,)
        return out

    def describe(self) -> dict[str, Any]:
        return self.schema.to_dict()


class Registry:
    """The tools of one run, and the check every call goes through before it runs."""

    def __init__(self, tools: list[Tool] | None = None):
        self.tools: dict[str, Tool] = {}
        for tool in tools or []:
            self.add(tool)

    def add(self, tool: Tool) -> Registry:
        if tool.name in self.tools:
            raise ValueError(f"duplicate tool {tool.name!r}")
        self.tools[tool.name] = tool
        return self

    def names(self) -> list[str]:
        return list(self.tools)

    def get(self, name: str) -> Tool:
        if name not in self.tools:
            raise ToolArgumentError(f"unknown tool {name!r} (this run has {', '.join(self.tools)})")
        return self.tools[name]

    def schemas(self) -> list[dict[str, Any]]:
        return [t.describe() for t in self.tools.values()]

    def check(self, name: str, args: dict[str, Any], ran: tuple[str, ...] = ()) -> str | None:
        """Why the call cannot run (unknown tool or argument, wrong type, missing prerequisite), or ``None``."""
        if name not in self.tools:
            return f"unknown tool {name!r} (this run has {', '.join(self.tools)})"
        try:
            self.tools[name].schema.coerce(dict(args))
        except ToolArgumentError as exc:
            return str(exc)
        missing = [r for r in self.tools[name].schema.requires if r not in ran]
        return f"{name}: it needs {missing} first" if missing else None

    def __contains__(self, name: str) -> bool:
        return name in self.tools


__all__ = ["KINDS", "TEXT", "NUMBER", "INTEGER", "CHOICE", "FLAG", "RECORD",
           "Param", "ToolSchema", "Tool", "Registry", "ToolArgumentError"]
