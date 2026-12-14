"""The boundary a request crosses before a model answers it: schema, then envelope, then a number or a refusal.

Why this exists
---------------
``pinneapple_analysis.uncertainty.prediction.GuardedPredictor`` already decides *whether a question is inside the
envelope the model was trained for* and, out of it, refuses or hands the case to a solver. What it does not do is
look at the request: an array reaches it already parsed, already in the right units, already in the right order.
Every serving layer in this project therefore grew its own parsing, and a parsed request is exactly where a wrong
unit stops being an error and becomes a number.

This module is that boundary, and it keeps two range checks apart because they answer different questions:

**The schema** is the contract with the caller: which fields exist, in which unit, inside which range. A request
that breaks it is *rejected* -- ``{"pressure": 3}`` for a field in Pa is not a hard question, it is a different
question, and answering it with 3 Pa is the mistake. Unknown fields are rejected too: a field the model does not
read is a field the caller believes is used.

**The envelope** is where the model is valid, measured from its training inputs. A request inside the schema and
outside the envelope is a *valid* question the model cannot answer: it is answered by the attached solver
(``outcome="fallback"``) or abstained from (``outcome="abstained"``), and never answered with an extrapolated number.

So there are four outcomes, and none of them is a number nobody can trace:

======================  ==========================================================================
``answered``            the model answered, inside the envelope
``fallback``            the model stepped aside and the solver answered, and the answer says so
``abstained``           no answer: outside the envelope and no solver attached, with the distance
``rejected``            the request never reached the model: the schema refused it, with every problem
======================  ==========================================================================

    >>> from pinneapple_tools.serving import Field, InputSchema, ServingBoundary
    >>> schema = InputSchema((Field("length", "m", low=0.1, high=10.0),))
    >>> schema.validate({"length": 2.0})
    []
    >>> schema.validate({"length": 20.0})[0]
    "'length' is 20 (m) and the model accepts [0.1, 10] m"
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["Field", "InputSchema", "Answer", "ServingBoundary", "OUTCOMES"]

#: The four things a request can turn into. See the module docstring.
OUTCOMES = ("answered", "fallback", "abstained", "rejected")


def _is_number(value: Any) -> bool:
    """A number a model can read. ``bool`` is excluded on purpose: ``True`` is not 1.0 in a units field."""
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


@dataclass(frozen=True)
class Field:
    """One input: its name, its unit, what it is, and the range the interface promises to accept.

    ``low``/``high`` bound the *interface*, not the model. They are what the caller may send, and they usually
    come from a piece of equipment or a design space rather than from the training set; the envelope is the other
    guard and it is measured, not declared.
    """

    name: str
    unit: str = ""
    kind: type = float
    low: float | None = None
    high: float | None = None
    required: bool = True
    description: str = ""

    def __post_init__(self) -> None:
        if self.kind not in (float, int, bool, str):
            raise ValueError(f"{self.name}: kind must be float, int, bool or str; got {self.kind!r}")
        if self.low is not None and self.high is not None and self.low > self.high:
            raise ValueError(f"{self.name}: low ({self.low}) is above high ({self.high})")

    def ranges(self) -> str:
        if self.kind is bool:
            return "true or false"
        if self.kind is str:
            return "a string"
        span = f"[{self.low:g}, {self.high:g}]" if self.low is not None and self.high is not None else "any value"
        return f"{span} {self.unit}".strip()

    def problem(self, value: Any) -> str | None:
        """Why ``value`` is not this field, or ``None`` when it is."""
        if self.kind is bool:
            return None if isinstance(value, bool) else f"'{self.name}' is {value!r} and the model takes true or false"
        if self.kind is str:
            return None if isinstance(value, str) else f"'{self.name}' is {value!r} and the model takes a string"
        if not _is_number(value):
            return f"'{self.name}' is {value!r} and the model takes a number"
        if self.kind is int and float(value) != int(value):
            return f"'{self.name}' is {value!r} and the model takes an integer"
        if self.low is not None or self.high is not None:
            lo = -np.inf if self.low is None else float(self.low)
            hi = np.inf if self.high is None else float(self.high)
            if not lo <= float(value) <= hi:
                return f"'{self.name}' is {float(value):g} ({self.unit}) and the model accepts {self.ranges()}"
        return None

    def read(self, payload: Mapping[str, Any]) -> tuple[Any, str | None]:
        """``(value, problem)`` for this field in ``payload``, accepting ``{"value": x, "unit": u}`` and refusing a
        unit that is not the field's rather than converting it."""
        if self.name not in payload:
            return None, None if not self.required else f"'{self.name}' ({self.unit or 'no unit'}) is missing"
        raw = payload[self.name]
        if isinstance(raw, Mapping) and "value" in raw:
            unit = raw.get("unit")
            if unit is not None and str(unit) != self.unit:
                return None, (f"'{self.name}' is given in {str(unit)!r} and the model takes {self.unit!r}: "
                              "convert it before sending, this boundary does not guess a conversion")
            raw = raw["value"]
        return raw, self.problem(raw)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "unit": self.unit, "kind": self.kind.__name__, "low": self.low,
                "high": self.high, "required": self.required, "description": self.description}


@dataclass(frozen=True)
class InputSchema:
    """The ordered fields of one request. The order is the order of the model's input vector, and it is here."""

    fields: tuple[Field, ...]
    name: str = "input"

    def __post_init__(self) -> None:
        names = [f.name for f in self.fields]
        if not names:
            raise ValueError("an input schema needs at least one field")
        duplicated = sorted({n for n in names if names.count(n) > 1})
        if duplicated:
            raise ValueError(f"the schema declares {duplicated} twice")

    @property
    def names(self) -> list[str]:
        return [f.name for f in self.fields]

    @property
    def n_fields(self) -> int:
        return len(self.fields)

    def validate(self, payload: Mapping[str, Any]) -> list[str]:
        """Every problem with ``payload``, in one list: a caller fixing them one per round trip is a caller who
        gives up. An empty list means the request may reach the model."""
        if not isinstance(payload, Mapping):
            return [f"a request is a mapping of field to value; got {type(payload).__name__}"]
        problems: list[str] = []
        known = set(self.names)
        unknown = sorted(set(payload) - known)
        if unknown:
            problems.append(
                f"{unknown} {'is' if len(unknown) == 1 else 'are'} not an input of this model (it reads "
                f"{self.names}); a field nobody reads is a field the caller believes is used"
            )
        for declared in self.fields:
            raw, problem = declared.read(payload)
            if problem:
                problems.append(problem)
        return problems

    def vector(self, payload: Mapping[str, Any]) -> np.ndarray:
        """The payload as the model's input row. Refuses a payload that does not validate: there is no version of
        this function that returns a row built from a rejected request."""
        problems = self.validate(payload)
        if problems:
            raise ValueError("; ".join(problems))
        values = []
        for declared in self.fields:
            raw, _ = declared.read(payload)
            values.append(float(int(raw)) if declared.kind in (int, bool) else
                          (raw if declared.kind is str else float(raw)))
        return np.asarray(values, dtype=float)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "fields": [f.to_dict() for f in self.fields]}


@dataclass
class Answer:
    """What came back for one request: one of :data:`OUTCOMES`, and the number only when there is one."""

    outcome: str
    value: float | None = None
    std: float | None = None
    lower: float | None = None
    upper: float | None = None
    unit: str = ""
    source: str = ""
    reason: str = ""
    status: str = ""
    distance: float | None = None
    problems: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.outcome not in OUTCOMES:
            raise ValueError(f"outcome must be one of {OUTCOMES}; got {self.outcome!r}")
        if self.outcome in ("abstained", "rejected") and self.value is not None:
            raise ValueError(f"an {self.outcome!r} answer carries no number: that is the whole point of it")

    @property
    def ok(self) -> bool:
        """Whether the caller got an answer it can use. A fallback is one; an abstention is not."""
        return self.outcome in ("answered", "fallback")

    def to_dict(self) -> dict[str, Any]:
        return {"outcome": self.outcome, "value": self.value, "std": self.std, "lower": self.lower,
                "upper": self.upper, "unit": self.unit, "source": self.source, "reason": self.reason,
                "status": self.status, "distance": self.distance, "problems": list(self.problems)}

    def describe(self) -> str:
        if not self.ok:
            return f"{self.outcome}: {self.reason}" + ("" if not self.problems else f" ({'; '.join(self.problems)})")
        width = "" if self.lower is None else f" [{self.lower:.4g}, {self.upper:.4g}]"
        return f"{self.outcome} by {self.source}: {self.value:.6g}{' ' + self.unit if self.unit else ''}{width}"


@dataclass
class ServingBoundary:
    """Schema, then envelope, then a number or a refusal -- in that order, with the reason kept.

    ``predictor`` is any :class:`~pinneapple_analysis.uncertainty.prediction.GuardedPredictor`: the envelope, the
    uncertainty interval and the solver fallback are its decisions, and this class does not repeat them. What it
    adds is the request: the fields, their units, and the refusal of everything the model does not read.
    """

    predictor: Any
    schema: InputSchema
    output_unit: str = ""
    name: str = ""

    def __post_init__(self) -> None:
        if int(self.schema.n_fields) != int(getattr(self.predictor.envelope, "dim", self.schema.n_fields)):
            raise ValueError(
                f"the schema has {self.schema.n_fields} field(s) and the applicability envelope was fitted on "
                f"{getattr(self.predictor.envelope, 'dim', '?')}; a column in the wrong place is a wrong answer "
                "that looks like a right one"
            )
        if list(getattr(self.predictor.envelope, "names", []) or []) and \
                list(self.predictor.envelope.names) != self.schema.names:
            raise ValueError(
                f"the schema names {self.schema.names} and the envelope was fitted on "
                f"{list(self.predictor.envelope.names)}; the order is the model's input order"
            )
        self.name = self.name or getattr(self.predictor, "name", "model")

    # ── one request ────────────────────────────────────────────────────────────────────────────────
    def predict(self, payload: Mapping[str, Any]) -> Answer:
        """Validate, check the envelope, answer or abstain. Never raises for a bad request: a boundary that throws
        is a boundary whose caller has to parse a traceback."""
        problems = self.schema.validate(payload)
        if problems:
            return Answer(outcome="rejected", reason="the request does not match the input schema", problems=problems)
        row = self.schema.vector(payload)
        try:
            prediction = self.predictor.predict(row.reshape(1, -1))
        except Exception as exc:                          # OutsideEnvelope, and anything the head raises
            status, distance = self._envelope_status(row)
            return Answer(outcome="abstained", reason=str(exc), status=status, distance=distance,
                          unit=self.output_unit, source="none")
        return Answer(outcome="fallback" if prediction.source[0] == "solver" else "answered",
                      value=float(prediction.value.reshape(-1)[0]),
                      std=float(prediction.std.reshape(-1)[0]),
                      lower=float(prediction.lower.reshape(-1)[0]),
                      upper=float(prediction.upper.reshape(-1)[0]),
                      unit=self.output_unit, source=str(prediction.source[0]),
                      status=str(prediction.status[0]), distance=float(prediction.distance[0]))

    def predict_many(self, payloads: Sequence[Mapping[str, Any]]) -> list[Answer]:
        """One answer per request, in order, each with its own outcome: a bad request in a batch does not fail the
        batch, and it does not silently disappear from it either."""
        return [self.predict(payload) for payload in payloads]

    # ── description ────────────────────────────────────────────────────────────────────────────────
    def _envelope_status(self, row: np.ndarray) -> tuple[str, float | None]:
        """The envelope's own words about the row, so an abstention says *why* and not only *no*."""
        assess = getattr(self.predictor.envelope, "assess", None)
        if assess is None:
            return "", None
        info = assess(row.reshape(1, -1))
        status = str(np.asarray(info.get("status"))[0])
        distance = float(np.asarray(info.get("knn_distance"))[0]) if "knn_distance" in info else None
        return status, distance

    def describe(self) -> dict[str, Any]:
        """The contract of this boundary, for a caller that has never seen the model."""
        return {"name": self.name, "input": self.schema.to_dict(), "output_unit": self.output_unit,
                "has_solver": getattr(self.predictor, "solver", None) is not None,
                "on_out_of_domain": getattr(self.predictor, "on_out_of_domain", ""),
                "level": getattr(self.predictor, "level", None),
                "outcomes": list(OUTCOMES)}
