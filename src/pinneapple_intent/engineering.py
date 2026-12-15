"""The structured engineering problem: requirements with their citations, the physics they imply, and the evidence
that answers each one, as one versioned document.

A :class:`StudyContract` is a study somebody asked for. This module is the document an engineering problem lives in
around it: the customer's requirements with the sentence and page each one came from, the components and equations
they imply, the boundary and initial conditions, the fidelity ladder, the decisions already taken, the simulations
that were run, and -- through :class:`Trace` -- the link from each requirement to the simulation, the metric and the
artifact that evidence it, **in both directions**::

    from pinneapple_intent.engineering import EngineeringProblem

    problem = EngineeringProblem.from_text('''
        REQ-001  max  cold_face_temperature  90 degC   [§4.2, p. 7]  "the cold face shall stay below 90 degC"
        REQ-002  min  wall_thickness  12 mm  [§2.1]
    ''', document="Forno TL1 - requisitos")

    problem.conflicts()                       # [] -- nothing contradictory in these two lines
    problem.requirement("REQ-001").bound      # <= 90 degC, still as written
    problem.unresolved()                      # any line the reader could not turn into a bounded quantity

What is reused, and what is deliberately not duplicated
-------------------------------------------------------
Nothing here re-models a study, a solver, a contract or a validation. The document *indexes* objects the library
already owns:

* **values and units** -- :class:`Bound` converts with :mod:`pinneapple_data.physical_units`, the same parser
  ``pp.design`` uses, so ``90 degC``, ``90 degC`` and ``363.15 K`` are one number here and everywhere;
* **the study** -- :class:`~pinneapple_intent.contract.StudyContract` is embedded nowhere and copied nowhere:
  :class:`Simulation.from_run` keeps its ``contract.id`` and the metrics the run measured, and
  :meth:`EngineeringProblem.from_study_contract` reads the equations, assumptions, limitations and the fidelity
  ladder out of the contract itself (:class:`~pinneapple_intent.contract.Rung` objects, not new ones);
* **validation** -- a VeriPhysics ``ValidationCase`` becomes a :class:`Simulation` through
  :meth:`Simulation.from_case`, by ``case_id`` and by the verdicts it already carries. The engineering document
  never decides whether a check passed; it records which check answered which requirement;
* **the elicitation draft** -- ``pinneapple_problemdesign.ProblemSpec`` is converted, not replaced:
  :meth:`EngineeringProblem.from_problem_spec` reads its free-text constraints, equations, boundary conditions and
  assumptions and records the rest as unresolved, because a draft has numbers with no units and sentences with no
  page;
* **provenance and identity** -- :class:`~pinneapple_intent.contract.Provenance` and ``contract.digest`` give the
  document the same rebuildable identity a study has.

A ``pinneapple_design.intent.spec.Quantity`` is *not* used for the bounds, and that is deliberate: its documented
convention is that the value is stored in SI, which is right for a study input and wrong for a requirement, because
a conflict message has to print ``90 degC`` as the customer wrote it next to ``338.15 K`` as the other side
requires. A :class:`Bound` is a number, the unit it was written in, and the SI conversion on demand.

Schema versions and migration
-----------------------------
The document says ``schema: pinneapple.engineering`` and ``schema_version: 1``. :data:`SUPPORTED_VERSIONS` names
every version :meth:`EngineeringProblem.migrate` can read, and the strategy is forward-only:

* **version 0** is the shape this repository already produces: requirements as free text with no unit, no relation
  and no citation, which is exactly ``ProblemSpec.physics.constraints`` and ``ProblemSpec.assumptions`` today.
  :meth:`EngineeringProblem.from_problem_spec` builds that document and returns the migrated one, so the draft
  path and the migration path are one code path and cannot drift. Every line becomes a requirement with
  ``status="unresolved"`` -- *not* a guessed bound -- and the document keeps the line as its ``text``;
* **version 1** is this module;
* a document from a **newer** version is refused with the version this library reads, the way
  ``pinneapple_analysis.design_study.spec`` refuses an unknown schema.

Every migrated document records what it did in :attr:`EngineeringProblem.migrations`, so a reader can tell a
requirement that came from a parsed sentence from one that came from a line of prose nobody has bounded yet.

What this does not do
---------------------
It does not read PDFs. :meth:`EngineeringProblem.from_text` takes text a caller already extracted (``pdftotext
-layout``, a supplier's e-mail, a page of a standard) and parses the one line form documented on that method; a
prose line it cannot bound becomes an unresolved requirement rather than a guess. It does not execute anything
either: a simulation enters the document from a run that already happened (:class:`Simulation.from_run`) or from a
case that was already assessed (:meth:`Simulation.from_case`).
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from pinneapple_data.physical_units import UnitError, dim_str, parse_unit

from .contract import Provenance, Rung, StudyContract, digest

__all__ = [
    "SCHEMA_ID", "SCHEMA_VERSION", "SUPPORTED_VERSIONS",
    "REQUIREMENT_STATUSES", "RELATIONS", "REQUIREMENT_KINDS", "PRIORITIES", "CONDITION_KINDS", "CONFLICT_KINDS",
    "STATUS_STATED", "STATUS_UNRESOLVED", "STATUS_ASSUMED", "STATUS_WAIVED",
    "RELATION_MIN", "RELATION_MAX", "RELATION_EQUALS", "RELATION_BETWEEN", "RELATION_NONE",
    "KIND_PERFORMANCE", "KIND_CONSTRAINT", "KIND_INTERFACE", "KIND_ENVIRONMENT", "KIND_SAFETY", "KIND_MATERIAL",
    "KIND_VERIFICATION", "KIND_INPUT",
    "CONFLICT_BOUNDS", "CONFLICT_UNITS", "CONFLICT_TRACE_UNITS",
    "Bound", "Citation", "Statement", "Requirement", "Component", "Condition", "DesignDecision", "Metric",
    "Simulation", "Trace", "Evidence", "Conflict", "EngineeringProblem",
]

#: ``schema`` of the document. ``schema_version`` (an int, not a suffix) is what version 0 and version 1 differ by,
#: so a reader can print the version it found and the versions it reads in one sentence.
SCHEMA_ID = "pinneapple.engineering"
SCHEMA_VERSION = 1
SUPPORTED_VERSIONS = (0, 1)

# ------------------------------------------------------------------ requirement vocabulary
STATUS_STATED = "stated"              # somebody wrote a bounded, checkable number
STATUS_UNRESOLVED = "unresolved"      # the requirement exists and nothing about it can be checked yet
STATUS_ASSUMED = "assumed"            # the engineering document supplies it, no customer sentence does
STATUS_WAIVED = "waived"              # explicitly out of scope; recorded so it is not silently dropped
REQUIREMENT_STATUSES = (STATUS_STATED, STATUS_UNRESOLVED, STATUS_ASSUMED, STATUS_WAIVED)

RELATION_MIN, RELATION_MAX = "min", "max"
RELATION_EQUALS, RELATION_BETWEEN, RELATION_NONE = "equals", "between", "none"
RELATIONS = (RELATION_MIN, RELATION_MAX, RELATION_EQUALS, RELATION_BETWEEN, RELATION_NONE)

KIND_PERFORMANCE, KIND_CONSTRAINT = "performance", "constraint"
KIND_INTERFACE, KIND_ENVIRONMENT = "interface", "environment"
KIND_SAFETY, KIND_MATERIAL, KIND_VERIFICATION, KIND_INPUT = (
    "safety", "material", "verification", "input")
REQUIREMENT_KINDS = (KIND_PERFORMANCE, KIND_CONSTRAINT, KIND_INTERFACE, KIND_ENVIRONMENT, KIND_SAFETY,
                     KIND_MATERIAL, KIND_VERIFICATION, KIND_INPUT)

PRIORITIES = ("must", "should", "may")

CONDITION_KINDS = ("boundary", "initial", "interface")

CONFLICT_BOUNDS = "bounds"             # two bounds on one quantity that cannot both hold
CONFLICT_UNITS = "units"               # two requirements on one quantity in different dimensions
CONFLICT_TRACE_UNITS = "trace_units"   # the metric offered as evidence is not the dimension required
CONFLICT_KINDS = (CONFLICT_BOUNDS, CONFLICT_UNITS, CONFLICT_TRACE_UNITS)

_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]*$")


def _key(name: str) -> str:
    """Two spellings of one quantity are one quantity: ``cold face temperature`` == ``cold_face_temperature``."""
    return re.sub(r"[^a-z0-9]+", "_", (name or "").lower()).strip("_")


def _num(value: float) -> str:
    return f"{float(value):g}"


# ============================================================================================== a number and its unit
@dataclass(frozen=True)
class Bound:
    """One side of a requirement: a number in the unit it was written in, or a word for a choice.

    The unit is parsed once, on construction, by :mod:`pinneapple_data.physical_units`, so an unknown unit or a
    number with no unit at all is refused *here* and never travels into a document that looks checkable. ``si`` is
    the same number in base units, which is what a comparison and therefore a conflict message works on.
    """
    value: float | str
    unit: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.value, str):
            if self.value.strip() == "":
                raise ValueError("a bound needs a value")
            if self.unit:
                raise ValueError(f"the choice {self.value!r} carries no unit, got {self.unit!r}")
            return
        if not str(self.unit).strip():
            raise ValueError(f"bound {self.value!r} has no unit: a number without one cannot be checked "
                             f"(write '1' or '-' for a dimensionless bound)")
        try:
            parse_unit(self.unit)
        except UnitError as exc:
            raise ValueError(f"bound {self.value} {self.unit!r}: {exc}") from None

    @property
    def is_choice(self) -> bool:
        return isinstance(self.value, str)

    @property
    def dim(self) -> tuple[int, ...] | None:
        """The dimension, or ``None`` for a choice (which has none and is compared by equality of words)."""
        return None if self.is_choice else parse_unit(self.unit).dim

    @property
    def si(self) -> float | None:
        return None if self.is_choice else float(parse_unit(self.unit).to_si(float(self.value)))

    def display(self) -> str:
        return self.value.strip() if self.is_choice else f"{_num(self.value)} {self.unit}".strip()

    def to_dict(self) -> dict[str, Any]:
        return {"value": self.value, "unit": self.unit}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | float | int | str) -> Bound:
        if isinstance(data, Bound):
            return data
        if isinstance(data, Mapping):
            return cls(data["value"], str(data.get("unit") or ""))
        return cls(data, "")


# ============================================================================================== where a claim came from
@dataclass(frozen=True)
class Citation:
    """The page a requirement was read from: which document, where in it, the words, and when it was read.

    ``sha256`` seals the text the quote was taken from (a page of a PDF, a line of an e-mail), so a quote that
    nobody can find again in the source is detectable rather than merely suspicious.
    """
    document: str
    locator: str = ""           # "§4.2, p. 7", "table 3", "e-mail 2026-11-30"
    quote: str = ""
    retrieved: str = ""         # ISO date the document was read
    sha256: str = ""            # SHA-256 of the text the quote was taken from

    def __post_init__(self) -> None:
        if not str(self.document or "").strip():
            raise ValueError("a citation needs the document it came from")

    def text(self) -> str:
        where = f"{self.document}, {self.locator}" if self.locator else self.document
        return f"{where}: {self.quote!r}" if self.quote else where

    def to_dict(self) -> dict[str, Any]:
        return {"document": self.document, "locator": self.locator, "quote": self.quote,
                "retrieved": self.retrieved, "sha256": self.sha256}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Citation:
        return cls(str(data.get("document") or ""), str(data.get("locator") or ""),
                   str(data.get("quote") or ""), str(data.get("retrieved") or ""), str(data.get("sha256") or ""))

    @classmethod
    def of_page(cls, document: str, page_text: str, *, page: int = 0, locator: str = "", quote: str = "",
                retrieved: str = "") -> Citation:
        """The citation of a page whose text is in hand -- the PDF path: the caller extracted the text, this records
        the page, the words and the hash of the page so the quote can be found again."""
        where = locator or (f"p. {page}" if page else "")
        return cls(document, where, quote, retrieved,
                   hashlib.sha256(page_text.encode("utf-8")).hexdigest()[:32])


@dataclass
class Statement:
    """A sentence the engineering document asserts: an assumption, a limitation, a modelling choice.

    ``pinneapple_problemdesign.Assumption`` carries a confidence and a ``needs_confirmation`` flag from the
    elicitation, and no citation; a statement here carries the citation and the answer, and
    :meth:`EngineeringProblem.from_problem_spec` converts one into the other without losing the confidence it had.
    """
    text: str
    citations: tuple[Citation, ...] = ()
    confidence: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "citations": [c.to_dict() for c in self.citations],
                "confidence": self.confidence}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | str) -> Statement:
        if isinstance(data, str):
            return cls(data)
        return cls(str(data.get("text") or ""), tuple(Citation.from_dict(c) for c in data.get("citations") or ()),
                   data.get("confidence"))


# ============================================================================================== the requirement
@dataclass
class Requirement:
    """One thing the system has to do, with the bound that makes it checkable and the page it was read from.

    ``relation`` says how ``limit`` (and ``upper``, for ``between``) constrain ``name``: ``<= 90 degC`` is
    ``relation="max", limit=Bound(90, "degC")``. A requirement whose bound is unknown is explicitly
    ``status="unresolved"`` with the open ``question`` next to it -- that is a state of the document, not a defect
    in it, and :meth:`EngineeringProblem.conflicts` never treats it as a bound.

    A requirement with no citation is allowed and is listed by :meth:`EngineeringProblem.coverage` as ``uncited``:
    blocking a document because a value came from a meeting is how documents stop being written down.
    """
    requirement_id: str
    text: str
    name: str = ""
    relation: str = RELATION_NONE
    limit: Bound | None = None
    upper: Bound | None = None
    status: str = STATUS_STATED
    kind: str = KIND_PERFORMANCE
    priority: str = "must"
    citations: tuple[Citation, ...] = ()
    rationale: str = ""
    question: str = ""

    def __post_init__(self) -> None:
        if not _ID.match(self.requirement_id or ""):
            raise ValueError(f"requirement id {self.requirement_id!r}: use letters, digits, '_', '.', ':' or '-'")
        if not str(self.text or "").strip() and not self.question:
            raise ValueError(f"{self.requirement_id}: a requirement needs a text or a question")
        if self.status not in REQUIREMENT_STATUSES:
            raise ValueError(f"{self.requirement_id}: status must be one of {REQUIREMENT_STATUSES}, "
                             f"got {self.status!r}")
        if self.relation not in RELATIONS:
            raise ValueError(f"{self.requirement_id}: relation must be one of {RELATIONS}, got {self.relation!r}")
        if self.kind not in REQUIREMENT_KINDS:
            raise ValueError(f"{self.requirement_id}: kind must be one of {REQUIREMENT_KINDS}, got {self.kind!r}")
        if self.priority not in PRIORITIES:
            raise ValueError(f"{self.requirement_id}: priority must be one of {PRIORITIES}, got {self.priority!r}")
        if self.status == STATUS_UNRESOLVED:
            if self.limit is not None:
                raise ValueError(f"{self.requirement_id}: an unresolved requirement carries no bound (it would be "
                                 f"a guess); drop the limit or say status='stated'")
            return
        if self.relation == RELATION_NONE:
            return
        if self.limit is None:
            raise ValueError(f"{self.requirement_id}: relation {self.relation!r} needs a limit")
        if not self.name.strip():
            raise ValueError(f"{self.requirement_id}: relation {self.relation!r} needs the quantity name it bounds")
        if self.relation == RELATION_BETWEEN:
            if self.upper is None:
                raise ValueError(f"{self.requirement_id}: 'between' needs an upper bound")
            if self.limit.dim != self.upper.dim:
                raise ValueError(f"{self.requirement_id}: between {self.limit.display()} and "
                                 f"{self.upper.display()} mixes {dim_str(self.limit.dim or ())} with "
                                 f"{dim_str(self.upper.dim or ())}")

    # ------------------------------------------------------------------ reading a requirement
    @property
    def checkable(self) -> bool:
        """Whether a measurement can answer it: a stated bound, on a number, with a relation."""
        return (self.status in (STATUS_STATED, STATUS_ASSUMED) and self.relation != RELATION_NONE
                and self.limit is not None and not self.limit.is_choice)

    @property
    def dim(self) -> tuple[int, ...] | None:
        return self.limit.dim if self.limit is not None else None

    def interval(self) -> tuple[float | None, float | None]:
        """The admissible interval in SI: ``(low, high)``, either side open. A bound that cannot be met by any
        number (``between 90 and 20``) comes back with ``low > high`` and is reported as a conflict."""
        if self.limit is None or self.limit.is_choice:
            return (None, None)
        low = self.limit.si
        if self.relation == RELATION_MIN:
            return (low, None)
        if self.relation == RELATION_MAX:
            return (None, low)
        if self.relation == RELATION_EQUALS:
            return (low, low)
        if self.relation == RELATION_BETWEEN and self.upper is not None and not self.upper.is_choice:
            return (low, self.upper.si)
        return (None, None)

    def accepted(self, value_si: float, *, tolerance: float | None = None) -> bool | None:
        """Whether ``value_si`` satisfies the requirement; ``None`` when it cannot be decided."""
        if not self.checkable:
            return None
        low, high = self.interval()
        if self.relation == RELATION_EQUALS:
            if low is None:
                return None
            slack = abs(tolerance) if tolerance is not None else 1e-9 * max(1.0, abs(low))
            return abs(value_si - low) <= slack
        if low is not None and value_si < low:
            return False
        if high is not None and value_si > high:
            return False
        return True

    def describe(self) -> str:
        """``cold_face_temperature <= 90 degC`` -- the requirement as the document reads it."""
        if self.relation == RELATION_NONE or self.limit is None:
            return self.text.strip()
        if self.relation == RELATION_BETWEEN and self.upper is not None:
            return f"{self.name} between {self.limit.display()} and {self.upper.display()}"
        operator = {RELATION_MIN: ">=", RELATION_MAX: "<=", RELATION_EQUALS: "="}[self.relation]
        return f"{self.name} {operator} {self.limit.display()}"

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.requirement_id, "text": self.text, "name": self.name, "relation": self.relation,
                "limit": None if self.limit is None else self.limit.to_dict(),
                "upper": None if self.upper is None else self.upper.to_dict(), "status": self.status,
                "kind": self.kind, "priority": self.priority,
                "citations": [c.to_dict() for c in self.citations], "rationale": self.rationale,
                "question": self.question}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Requirement:
        return cls(requirement_id=str(data.get("id") or data.get("requirement_id") or ""),
                   text=str(data.get("text") or ""), name=str(data.get("name") or ""),
                   relation=str(data.get("relation") or RELATION_NONE),
                   limit=None if data.get("limit") is None else Bound.from_dict(data["limit"]),
                   upper=None if data.get("upper") is None else Bound.from_dict(data["upper"]),
                   status=str(data.get("status") or STATUS_STATED), kind=str(data.get("kind") or KIND_PERFORMANCE),
                   priority=str(data.get("priority") or "must"),
                   citations=tuple(Citation.from_dict(c) for c in data.get("citations") or ()),
                   rationale=str(data.get("rationale") or ""), question=str(data.get("question") or ""))

    @classmethod
    def unresolved(cls, requirement_id: str, text: str, *, question: str = "", kind: str = KIND_PERFORMANCE,
                   citations: Iterable[Citation] = ()) -> Requirement:
        """A requirement that exists and cannot be checked yet -- the explicit state the document keeps instead of
        inventing a bound."""
        return cls(requirement_id, text, status=STATUS_UNRESOLVED, question=question or
                   "no bounded, checkable value was read for this requirement", kind=kind,
                   citations=tuple(citations))


# ============================================================================================== the rest of the system
@dataclass
class Component:
    """A physical part of the system, with the properties the requirements lean on."""
    component_id: str
    name: str
    role: str = ""
    material: str = ""
    properties: dict[str, Bound] = field(default_factory=dict)
    citations: tuple[Citation, ...] = ()

    def __post_init__(self) -> None:
        if not _ID.match(self.component_id or ""):
            raise ValueError(f"component id {self.component_id!r}: use letters, digits, '_', '.', ':' or '-'")
        self.properties = {k: Bound.from_dict(v) for k, v in dict(self.properties).items()}

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.component_id, "name": self.name, "role": self.role, "material": self.material,
                "properties": {k: v.to_dict() for k, v in self.properties.items()},
                "citations": [c.to_dict() for c in self.citations]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Component:
        return cls(str(data.get("id") or ""), str(data.get("name") or ""), str(data.get("role") or ""),
                   str(data.get("material") or ""),
                   {k: Bound.from_dict(v) for k, v in (data.get("properties") or {}).items()},
                   tuple(Citation.from_dict(c) for c in data.get("citations") or ()))


@dataclass
class Condition:
    """A boundary, initial or interface condition: where it acts, what it holds, and the page it came from."""
    kind: str
    where: str
    value: Bound | None = None
    text: str = ""
    citations: tuple[Citation, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in CONDITION_KINDS:
            raise ValueError(f"condition kind must be one of {CONDITION_KINDS}, got {self.kind!r}")
        if not str(self.where or "").strip():
            raise ValueError(f"{self.kind} condition: say where it acts")

    def describe(self) -> str:
        held = self.value.display() if self.value is not None else (self.text or "stated in words only")
        return f"{self.kind} @ {self.where}: {held}"

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "where": self.where, "value": None if self.value is None else self.value.to_dict(),
                "text": self.text, "citations": [c.to_dict() for c in self.citations]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Condition:
        return cls(str(data.get("kind") or "boundary"), str(data.get("where") or ""),
                   None if data.get("value") is None else Bound.from_dict(data["value"]),
                   str(data.get("text") or ""), tuple(Citation.from_dict(c) for c in data.get("citations") or ()))


@dataclass
class DesignDecision:
    """A choice that was made, what it cost, and the requirements it touches.

    ``affects`` is validated against the requirements of the document, so a decision can be found from a
    requirement and a requirement from the decision that shaped it.
    """
    decision_id: str
    text: str
    rationale: str = ""
    alternatives: tuple[str, ...] = ()
    decided_at: str = ""
    decided_by: str = ""
    affects: tuple[str, ...] = ()
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not _ID.match(self.decision_id or ""):
            raise ValueError(f"decision id {self.decision_id!r}: use letters, digits, '_', '.', ':' or '-'")
        if not str(self.text or "").strip():
            raise ValueError(f"{self.decision_id}: a decision needs its text")

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.decision_id, "text": self.text, "rationale": self.rationale,
                "alternatives": list(self.alternatives), "decided_at": self.decided_at,
                "decided_by": self.decided_by, "affects": list(self.affects), "evidence": list(self.evidence)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DesignDecision:
        return cls(str(data.get("id") or ""), str(data.get("text") or ""), str(data.get("rationale") or ""),
                   tuple(data.get("alternatives") or ()), str(data.get("decided_at") or ""),
                   str(data.get("decided_by") or ""), tuple(data.get("affects") or ()),
                   tuple(data.get("evidence") or ()))


@dataclass
class Metric:
    """One number a simulation reported, with its unit, the verdict that came with it and the rung that produced it.

    ``passed`` is copied from the run or the case and never recomputed here: whether a check passed is decided by
    the thing that ran it. What this module decides is whether the number *answers a requirement*, which is a
    different question and is answered by :meth:`EngineeringProblem.evidence_for`.
    """
    name: str
    value: float | None = None
    unit: str = ""
    tolerance: float | None = None
    source: str = ""
    passed: bool | None = None

    def __post_init__(self) -> None:
        if self.value is not None and not str(self.unit or "").strip():
            raise ValueError(f"metric {self.name!r}: a value with no unit cannot be traced to a requirement")

    @property
    def dim(self) -> tuple[int, ...] | None:
        return None if self.value is None else parse_unit(self.unit).dim

    @property
    def si(self) -> float | None:
        return None if self.value is None else float(parse_unit(self.unit).to_si(float(self.value)))

    def display(self) -> str:
        return f"{_num(self.value)} {self.unit}".strip() if self.value is not None else "not computed"

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "value": self.value, "unit": self.unit, "tolerance": self.tolerance,
                "source": self.source, "passed": self.passed}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Metric:
        return cls(str(data.get("name") or ""), data.get("value"), str(data.get("unit") or ""),
                   data.get("tolerance"), str(data.get("source") or ""), data.get("passed"))


@dataclass
class Simulation:
    """A study that was run, as the evidence side of the trace: the contract it came from, the rungs that ran, the
    numbers they measured, the files they left and the validation cases that judged them.

    Built from an existing object, never from numbers copied out of one: :meth:`from_run` reads a
    :class:`~pinneapple_intent.execute.StudyRun` and :meth:`from_case` reads a VeriPhysics ``ValidationCase``.
    """
    simulation_id: str
    title: str = ""
    family: str = ""
    mode: str = ""
    contract_id: str = ""
    decision: str = ""
    rungs: tuple[str, ...] = ()
    metrics: dict[str, Metric] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)
    case_ids: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not _ID.match(self.simulation_id or ""):
            raise ValueError(f"simulation id {self.simulation_id!r}: use letters, digits, '_', '.', ':' or '-'")
        self.metrics = {k: v if isinstance(v, Metric) else Metric.from_dict(v) for k, v in dict(self.metrics).items()}

    def metric(self, name: str) -> Metric:
        if name not in self.metrics:
            raise KeyError(f"{self.simulation_id} has no metric {name!r}; it reports {sorted(self.metrics)}")
        return self.metrics[name]

    def artifact(self, label: str) -> str:
        if label not in self.artifacts:
            raise KeyError(f"{self.simulation_id} declares no artifact {label!r}; it wrote {sorted(self.artifacts)}")
        return self.artifacts[label]

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.simulation_id, "title": self.title, "family": self.family, "mode": self.mode,
                "contract_id": self.contract_id, "decision": self.decision, "rungs": list(self.rungs),
                "metrics": {k: v.to_dict() for k, v in self.metrics.items()}, "artifacts": dict(self.artifacts),
                "case_ids": list(self.case_ids), "evidence_ids": list(self.evidence_ids)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Simulation:
        return cls(str(data.get("id") or data.get("simulation_id") or ""), str(data.get("title") or ""),
                   str(data.get("family") or ""), str(data.get("mode") or ""),
                   str(data.get("contract_id") or ""), str(data.get("decision") or ""),
                   tuple(data.get("rungs") or ()),
                   {k: Metric.from_dict(v) for k, v in (data.get("metrics") or {}).items()},
                   {str(k): str(v) for k, v in (data.get("artifacts") or {}).items()},
                   tuple(data.get("case_ids") or ()), tuple(data.get("evidence_ids") or ()))

    # ------------------------------------------------------------------ from what the library already produced
    @classmethod
    def from_run(cls, run: Any, *, simulation_id: str = "") -> Simulation:
        """The evidence of a finished :class:`~pinneapple_intent.execute.StudyRun`.

        The metric names and units come from the family's ``Measurement``s, so a run of the heat-wall ladder reports
        ``cold_face_temperature`` in ``K`` without this module knowing what a heat wall is. The artifacts are the
        files the run wrote (``contract``, ``run``, ``report``, ``trust``) with their paths.
        """
        metrics: dict[str, Metric] = {}
        rungs: list[str] = []
        for name, measurement in dict(run.measurements).items():
            rungs.append(name)
            if not getattr(measurement, "ran", False):
                continue
            units = dict(getattr(measurement, "units", {}) or {})
            passed = bool(getattr(measurement, "passed", False))
            for output, value in dict(getattr(measurement, "outputs", {}) or {}).items():
                unit = units.get(output, "")
                if value is None or not str(unit).strip():
                    continue
                try:
                    metric = Metric(output, float(value), unit, source=name, passed=passed)
                except (ValueError, UnitError):
                    continue
                # the same preference ``StudyRun.qoi`` uses: the refined solver, then the solver, then the closed
                # form; a metric keeps coming from the most reliable rung that reported it
                if output not in metrics or _rank(name) > _rank(metrics[output].source):
                    metrics[output] = metric
        contract = getattr(run, "contract", None)
        return cls(simulation_id or f"SIM-{run.family}", title=getattr(contract, "title", "") or run.family,
                   family=str(run.family), mode=str(getattr(contract, "mode", "")),
                   contract_id=str(getattr(contract, "id", "")), decision=str(run.decision), rungs=tuple(rungs),
                   metrics=metrics, artifacts={str(k): str(v) for k, v in dict(run.files).items()})

    @classmethod
    def from_case(cls, case: Any, *, simulation_id: str = "") -> Simulation:
        """The evidence of a VeriPhysics ``ValidationCase``: its verdicts become the metrics, by ``check_id``.

        A check has no unit, so a check metric is a verdict rather than a measurement: it can evidence a
        requirement of kind ``verification`` but a dimensional requirement is not answered by it, and
        :meth:`EngineeringProblem.evidence_for` says so instead of comparing a boolean to a temperature. The
        percent errors of the case's reference comparisons are carried as metrics with unit ``%``.
        """
        metrics: dict[str, Metric] = {}
        for check in getattr(case, "checks", ()) or ():
            metrics[str(check.check_id)] = Metric(str(check.check_id), None, "", source=str(case.case_id),
                                                  passed=check.passed)
        for reference in getattr(case, "references", ()) or ():
            declared = float(getattr(getattr(case, "profile", None), "target_error_pct", 0.0) or 0.0)
            tolerance_pct = reference.tolerance_pct if reference.tolerance_pct is not None else declared
            metrics[f"{reference.evidence_id}.error"] = Metric(
                f"{reference.evidence_id}.error", float(reference.value_pct), "%",
                tolerance=tolerance_pct / 100.0, source=str(case.case_id),
                passed=reference.within(declared))
        evidence = tuple(str(c.evidence) for c in getattr(case, "checks", ()) or () if getattr(c, "evidence", ""))
        return cls(simulation_id or str(case.case_id), title=str(getattr(case, "title", "")),
                   decision=str(case.assess().status), metrics=metrics, case_ids=(str(case.case_id),),
                   evidence_ids=evidence)


@dataclass
class Trace:
    """One link of the chain: this requirement is evidenced by this metric of this simulation, in this artifact.

    The chain is ``requirement -> simulation -> metric -> artifact``, and every element is checked to exist when the
    document is built, so a trace cannot point at a metric nobody computes or a file nobody wrote. Both directions
    read the same records: :meth:`EngineeringProblem.evidence_for` walks forward,
    :meth:`EngineeringProblem.requirements_for_artifact` walks back.
    """
    requirement: str
    simulation: str
    metric: str
    artifact: str = ""
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"requirement": self.requirement, "simulation": self.simulation, "metric": self.metric,
                "artifact": self.artifact, "note": self.note}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Trace:
        return cls(str(data.get("requirement") or ""), str(data.get("simulation") or ""),
                   str(data.get("metric") or ""), str(data.get("artifact") or ""), str(data.get("note") or ""))


@dataclass
class Conflict:
    """Two sides of the document that cannot both be true, with the numbers that make it so."""
    kind: str
    left: str
    right: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "left": self.left, "right": self.right, "message": self.message}


@dataclass
class Evidence:
    """One answered requirement: the trace, the number that answers it, and whether it does."""
    trace: Trace
    requirement: Requirement
    metric: Metric
    satisfied: bool | None
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {"trace": self.trace.to_dict(), "requirement": self.requirement.requirement_id,
                "metric": self.metric.to_dict(), "satisfied": self.satisfied, "message": self.message}


# ============================================================================================== the document
@dataclass
class EngineeringProblem:
    """The engineering problem, versioned: requirements, physics, fidelity, decisions and the evidence for each.

    ``validate()`` runs on construction and raises :class:`~pinneapple_design.intent.spec.SpecError` with every
    problem it found, because a document whose trace points at a metric nobody computes is worse than no document.
    Contradictions are **not** a construction error: a contradictory specification is a real state of a real
    project, and :meth:`conflicts` reports it with both sides and both numbers so it can be taken back to whoever
    wrote it. Refusing to load it would only hide it.
    """
    title: str = ""
    goal: str = ""
    domain: str = ""
    requirements: list[Requirement] = field(default_factory=list)
    components: list[Component] = field(default_factory=list)
    equations: list[str] = field(default_factory=list)
    assumptions: list[Statement] = field(default_factory=list)
    limitations: list[Statement] = field(default_factory=list)
    conditions: list[Condition] = field(default_factory=list)
    fidelity: list[Rung] = field(default_factory=list)
    decisions: list[DesignDecision] = field(default_factory=list)
    simulations: list[Simulation] = field(default_factory=list)
    traces: list[Trace] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    migrations: list[str] = field(default_factory=list)
    provenance: Provenance = field(default_factory=Provenance)

    def __post_init__(self) -> None:
        problems = self.validate()
        if problems:
            raise ValueError("engineering problem: " + "; ".join(problems))

    # ------------------------------------------------------------------ identity
    @property
    def id(self) -> str:
        """SHA-256 of the document without its creation timestamp: the same problem has the same id."""
        doc = self.to_dict()
        doc["provenance"].pop("created_at", None)
        return digest(doc)

    @property
    def status(self) -> str:
        if self.conflicts():
            return "conflicted"
        if self.unresolved():
            return "unresolved"
        if any(not self.evidence_for(r.requirement_id) for r in self.requirements):
            return "partially evidenced"
        return "evidenced"

    # ------------------------------------------------------------------ lookups
    def requirement(self, requirement_id: str) -> Requirement:
        for requirement in self.requirements:
            if requirement.requirement_id == requirement_id:
                return requirement
        raise KeyError(f"no requirement {requirement_id!r}; the document has "
                       f"{sorted(r.requirement_id for r in self.requirements)}")

    def simulation(self, simulation_id: str) -> Simulation:
        for simulation in self.simulations:
            if simulation.simulation_id == simulation_id:
                return simulation
        raise KeyError(f"no simulation {simulation_id!r}; the document has "
                       f"{sorted(s.simulation_id for s in self.simulations)}")

    def unresolved(self) -> list[Requirement]:
        return [r for r in self.requirements if r.status == STATUS_UNRESOLVED]

    # ------------------------------------------------------------------ traceability, both directions
    def evidence_for(self, requirement_id: str) -> list[Evidence]:
        """Forward: everything that evidences one requirement, with the verdict on each number."""
        requirement = self.requirement(requirement_id)
        found: list[Evidence] = []
        for trace in self.traces:
            if trace.requirement != requirement_id:
                continue
            metric = self.simulation(trace.simulation).metric(trace.metric)
            satisfied, message = _judge(requirement, metric, self.simulation(trace.simulation))
            found.append(Evidence(trace, requirement, metric, satisfied, message))
        return found

    def requirements_for_artifact(self, artifact: str) -> list[Requirement]:
        """Backward: the requirements an artifact claims to satisfy. ``artifact`` is the label a simulation
        declared (``"report"``) or the path it wrote (``"study_runs/abc/report.md"``)."""
        seen: list[Requirement] = []
        for trace in self.traces:
            if trace.artifact != artifact:
                continue
            requirement = self.requirement(trace.requirement)
            if requirement not in seen:
                seen.append(requirement)
        return seen

    def requirements_for_simulation(self, simulation_id: str) -> list[Requirement]:
        self.simulation(simulation_id)          # refuse an id the document does not have
        seen: list[Requirement] = []
        for trace in self.traces:
            if trace.simulation == simulation_id:
                requirement = self.requirement(trace.requirement)
                if requirement not in seen:
                    seen.append(requirement)
        return seen

    def artifacts_for(self, requirement_id: str) -> list[str]:
        """Every artifact, as the path it was written to, that carries evidence for one requirement."""
        paths = []
        for trace in self.traces:
            if trace.requirement != requirement_id or not trace.artifact:
                continue
            path = self.simulation(trace.simulation).artifact(trace.artifact)
            if path not in paths:
                paths.append(path)
        return paths

    def decisions_for(self, requirement_id: str) -> list[DesignDecision]:
        return [d for d in self.decisions if requirement_id in d.affects]

    def coverage(self) -> dict[str, Any]:
        """The one-line state of the document: how many requirements are evidenced, unresolved, uncited, uncovered."""
        evidenced, uncovered, failed = [], [], []
        for requirement in self.requirements:
            evidence = self.evidence_for(requirement.requirement_id)
            if evidence:
                evidenced.append(requirement.requirement_id)
                if any(e.satisfied is False for e in evidence):
                    failed.append(requirement.requirement_id)
            elif requirement.status != STATUS_UNRESOLVED:
                uncovered.append(requirement.requirement_id)
        return {"requirements": len(self.requirements), "evidenced": len(evidenced),
                "unresolved": len(self.unresolved()), "uncited": len([r for r in self.requirements if not r.citations]),
                "conflicts": len(self.conflicts()), "uncovered": uncovered, "contradicted": failed,
                "simulations": len(self.simulations), "traces": len(self.traces)}

    # ------------------------------------------------------------------ conflicts
    def conflicts(self) -> list[Conflict]:
        """Every pair of claims that cannot both hold, with the numbers.

        Three kinds are reported, and nothing else: a pair of **bounds** on one quantity whose intervals are
        disjoint (including a single ``between`` whose lower bound is above its upper), a pair of requirements on one
        quantity written in **different dimensions** (``12 mm`` and ``3 kg/s`` are not two limits, they are two
        mistakes), and a trace whose **metric is in another dimension** than the requirement it claims to answer.
        Two bounds in the same direction (``<= 90 degC`` and ``<= 65 degC``) are deliberately *not* a conflict: the
        tighter one wins, which is a refinement of the same claim, not a contradiction of it.
        """
        found: list[Conflict] = []
        for requirement in self.requirements:
            low, high = requirement.interval()
            if low is not None and high is not None and low > high:
                lower, upper = _sides(requirement)
                found.append(Conflict(CONFLICT_BOUNDS, requirement.requirement_id, requirement.requirement_id,
                                      f"{requirement.requirement_id} is empty on its own: it asks for "
                                      f"{requirement.describe()}, so the lower bound sits "
                                      f"{_difference(low - high, _unit_of(upper))} above the upper bound"))
        groups: dict[str, list[Requirement]] = {}
        for requirement in self.requirements:
            if requirement.limit is not None and requirement.relation != RELATION_NONE:
                groups.setdefault(_key(requirement.name), []).append(requirement)
        for name, group in groups.items():
            for i, left in enumerate(group):
                for right in group[i + 1:]:
                    if left.dim != right.dim:
                        found.append(Conflict(
                            CONFLICT_UNITS, left.requirement_id, right.requirement_id,
                            f"{left.requirement_id} bounds {name} as {left.limit.display()} "
                            f"({dim_str(left.dim or ())}) and {right.requirement_id} bounds it as "
                            f"{right.limit.display()} ({dim_str(right.dim or ())}): they are not the same physical "
                            f"quantity, so neither can check the other"))
                        continue
                    lows = [(b, r) for r in (left, right) for b in (_sides(r)[0],) if b is not None]
                    highs = [(b, r) for r in (left, right) for b in (_sides(r)[1],) if b is not None]
                    if not lows or not highs:
                        continue
                    low_bound, low_from = max(lows, key=lambda pair: pair[0].si)
                    high_bound, high_from = min(highs, key=lambda pair: pair[0].si)
                    gap = low_bound.si - high_bound.si
                    if gap > 0:
                        found.append(Conflict(
                            CONFLICT_BOUNDS, left.requirement_id, right.requirement_id,
                            f"{left.requirement_id} requires {left.describe()} and {right.requirement_id} requires "
                            f"{right.describe()}: on {name} both cannot hold -- {low_from.requirement_id} forces at "
                            f"least {low_bound.display()} while {high_from.requirement_id} allows at most "
                            f"{high_bound.display()}, {_difference(gap, _unit_of(high_bound))} apart"))
        for trace in self.traces:
            requirement = self.requirement(trace.requirement)
            simulation = self.simulation(trace.simulation)
            metric = simulation.metric(trace.metric)
            if requirement.dim is None or metric.dim is None or requirement.dim == metric.dim:
                continue
            found.append(Conflict(
                CONFLICT_TRACE_UNITS, trace.requirement, trace.simulation,
                f"{trace.simulation} measures {metric.name} as {metric.display()} "
                f"({dim_str(metric.dim)}) and it is offered as evidence for {trace.requirement}, which bounds "
                f"{requirement.describe()} ({dim_str(requirement.dim)})"))
        return found

    # ------------------------------------------------------------------ validation
    def validate(self) -> list[str]:
        """Every structural problem in the document, as sentences. Empty means it can be filed."""
        problems: list[str] = []
        seen: set[str] = set()
        for requirement in self.requirements:
            if requirement.requirement_id in seen:
                problems.append(f"duplicate requirement id {requirement.requirement_id!r}")
            seen.add(requirement.requirement_id)
        for label, items, attribute in (("component", self.components, "component_id"),
                                        ("decision", self.decisions, "decision_id"),
                                        ("simulation", self.simulations, "simulation_id")):
            ids = [getattr(item, attribute) for item in items]
            duplicates = sorted({i for i in ids if ids.count(i) > 1})
            if duplicates:
                problems.append(f"duplicate {label} id(s) {duplicates}")
        requirement_ids = {r.requirement_id for r in self.requirements}
        simulation_ids = {s.simulation_id for s in self.simulations}
        for trace in self.traces:
            if trace.requirement not in requirement_ids:
                problems.append(f"trace points at requirement {trace.requirement!r}, which the document does not "
                                f"have ({sorted(requirement_ids)})")
            if trace.simulation not in simulation_ids:
                problems.append(f"trace points at simulation {trace.simulation!r}, which the document does not "
                                f"have ({sorted(simulation_ids)})")
                continue
            simulation = self.simulation(trace.simulation)
            if trace.metric not in simulation.metrics:
                problems.append(f"trace {trace.requirement}->{trace.simulation} names metric {trace.metric!r}, "
                                f"which that simulation does not report ({sorted(simulation.metrics)})")
            if trace.artifact and trace.artifact not in simulation.artifacts:
                problems.append(f"trace {trace.requirement}->{trace.simulation} names artifact "
                                f"{trace.artifact!r}, which that simulation did not write "
                                f"({sorted(simulation.artifacts)})")
        for decision in self.decisions:
            for affected in decision.affects:
                if affected not in requirement_ids:
                    problems.append(f"decision {decision.decision_id} affects requirement {affected!r}, which the "
                                    f"document does not have")
        for rung in self.fidelity:
            if rung.name not in tuple(_ladder_names()):
                problems.append(f"fidelity level {rung.name!r} is not one of the rungs a study runs "
                                f"({list(_ladder_names())})")
        return problems

    # ------------------------------------------------------------------ building up
    def with_requirement(self, requirement: Requirement) -> EngineeringProblem:
        return replace(self, requirements=[*self.requirements, requirement])

    def with_simulation(self, simulation: Simulation) -> EngineeringProblem:
        return replace(self, simulations=[*self.simulations, simulation])

    def with_trace(self, trace: Trace) -> EngineeringProblem:
        return replace(self, traces=[*self.traces, trace])

    def with_decision(self, decision: DesignDecision) -> EngineeringProblem:
        return replace(self, decisions=[*self.decisions, decision])

    def with_run(self, run: Any, *, traces: Sequence[Trace] = (), simulation_id: str = "") -> EngineeringProblem:
        """Attach a finished study run and, with it, the traces that say what it evidences."""
        return replace(self, simulations=[*self.simulations, Simulation.from_run(run, simulation_id=simulation_id)],
                       traces=[*self.traces, *traces])

    # ------------------------------------------------------------------ documents
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_ID, "schema_version": SCHEMA_VERSION,
            "id": None, "status": self.status,
            "title": self.title, "goal": self.goal, "domain": self.domain,
            "requirements": [r.to_dict() for r in self.requirements],
            "components": [c.to_dict() for c in self.components],
            "physics": {"equations": list(self.equations),
                        "assumptions": [s.to_dict() for s in self.assumptions],
                        "limitations": [s.to_dict() for s in self.limitations],
                        "conditions": [c.to_dict() for c in self.conditions]},
            "fidelity": [_rung_to_dict(r) for r in self.fidelity],
            "decisions": [d.to_dict() for d in self.decisions],
            "simulations": [s.to_dict() for s in self.simulations],
            "traces": [t.to_dict() for t in self.traces],
            "notes": list(self.notes), "migrations": list(self.migrations),
            "provenance": self.provenance.to_dict(),
        }

    def to_json(self, indent: int = 2) -> str:
        doc = dict(self.to_dict())
        doc["id"] = self.id
        return json.dumps(doc, indent=indent, sort_keys=False, default=str)

    def to_yaml(self) -> str:
        import yaml  # noqa: PLC0415 - imported where a YAML document is actually written
        doc = dict(self.to_dict())
        doc["id"] = self.id
        return yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)

    def write(self, path: str) -> str:
        """Write JSON or YAML by suffix; returns the path."""
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_yaml() if target.suffix.lower() in (".yaml", ".yml") else self.to_json(),
                          encoding="utf-8")
        return str(target)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> EngineeringProblem:
        """Read a document of any :data:`SUPPORTED_VERSIONS`; a newer version is refused with what is read."""
        return cls.migrate(doc)

    @classmethod
    def read(cls, path: str) -> EngineeringProblem:
        target = Path(path).expanduser()
        text = target.read_text(encoding="utf-8")
        if target.suffix.lower() in (".yaml", ".yml"):
            import yaml  # noqa: PLC0415
            return cls.from_dict(yaml.safe_load(text) or {})
        return cls.from_dict(json.loads(text))

    @classmethod
    def load(cls, path: str) -> EngineeringProblem:
        """Alias of :meth:`read`, for callers that think of the document as a file of requirements."""
        return cls.read(path)

    # ------------------------------------------------------------------ migration
    @classmethod
    def migrate(cls, doc: Mapping[str, Any]) -> EngineeringProblem:
        """Read a document of an older version and report what the migration had to decide.

        Version 0 is the free-text shape: requirements with no unit, no relation and no citation, which is what
        ``ProblemSpec`` holds today. Migration never invents a bound -- a v0 line becomes a requirement with
        ``status="unresolved"`` -- so the migrated document says what it does not know in the same place a parsed
        one says what it does.
        """
        if not isinstance(doc, Mapping):
            raise ValueError(f"an engineering problem is a mapping, got {type(doc).__name__}")
        schema = doc.get("schema", SCHEMA_ID)
        if schema != SCHEMA_ID:
            raise ValueError(f"not a {SCHEMA_ID} document: schema {schema!r}")
        version = doc.get("schema_version")
        version = 0 if version is None else int(version)
        if version not in SUPPORTED_VERSIONS:
            raise ValueError(f"schema_version {version} is not one this library reads; it reads "
                             f"{list(SUPPORTED_VERSIONS)} (the newest is {SCHEMA_VERSION})")
        migrations: list[str] = []
        if version == 0:
            doc, migrations = _migrate_v0(doc)
        return cls._from_v1(doc, [*migrations, *doc.get("migrations", [])])

    @classmethod
    def _from_v1(cls, doc: Mapping[str, Any], migrations: Sequence[str]) -> EngineeringProblem:
        physics = doc.get("physics") or {}
        prov = doc.get("provenance") or {}
        return cls(
            title=str(doc.get("title") or ""), goal=str(doc.get("goal") or ""), domain=str(doc.get("domain") or ""),
            requirements=[Requirement.from_dict(r) for r in doc.get("requirements") or ()],
            components=[Component.from_dict(c) for c in doc.get("components") or ()],
            equations=[str(e) for e in physics.get("equations") or ()],
            assumptions=[Statement.from_dict(s) for s in physics.get("assumptions") or ()],
            limitations=[Statement.from_dict(s) for s in physics.get("limitations") or ()],
            conditions=[Condition.from_dict(c) for c in physics.get("conditions") or ()],
            fidelity=[_rung_from_dict(r) for r in doc.get("fidelity") or ()],
            decisions=[DesignDecision.from_dict(d) for d in doc.get("decisions") or ()],
            simulations=[Simulation.from_dict(s) for s in doc.get("simulations") or ()],
            traces=[Trace.from_dict(t) for t in doc.get("traces") or ()],
            notes=[str(n) for n in doc.get("notes") or ()], migrations=[str(m) for m in migrations],
            provenance=Provenance(text=prov.get("text", ""), compiler=prov.get("compiler", "deterministic"),
                                  llm=prov.get("llm", ""), llm_note=prov.get("llm_note", ""),
                                  library_version=prov.get("library_version", ""),
                                  created_at=prov.get("created_at", ""), seed=int(prov.get("seed", 0) or 0)),
        )

    # ------------------------------------------------------------------ adapters: what the library already holds
    @classmethod
    def from_study_contract(cls, contract: StudyContract, *, title: str = "") -> EngineeringProblem:
        """The physics side of a study contract, read out of the contract and not retyped.

        The equations, assumptions, limitations and references are the family's own, the fidelity levels are the
        contract's :class:`Rung` objects (packages, executables and availability included), and a ``missing`` value
        becomes an unresolved requirement carrying the contract's question -- the same ``missing`` the runner
        refuses to guess. Requirements that the contract cannot know (what the customer wants the number to be)
        are not invented here.
        """
        requirements = []
        for question in contract.questions:
            requirements.append(Requirement.unresolved(
                f"REQ-{question.slot}", question.text, question=question.text, kind=KIND_INPUT,
                citations=(Citation(contract.title or contract.family, "study contract",
                                    contract.provenance.text),) if contract.provenance.text else ()))
        for issue in contract.issues:
            requirements.append(Requirement.unresolved(f"REQ-{_key(issue)[:24]}", issue, kind=KIND_INPUT))
        return cls(
            title=title or contract.title or contract.family, goal=contract.objective, domain=contract.domain,
            requirements=requirements, equations=list(contract.equations),
            assumptions=[Statement(a) for a in contract.assumptions],
            limitations=[Statement(statement) for statement in contract.limitations],
            fidelity=list(contract.ladder),
            notes=[f"read from study contract {contract.id} ({contract.family}, {contract.mode}); validation "
                   f"steps: {', '.join(contract.validation) or 'none'}"] if contract.validation else
                  [f"read from study contract {contract.id} ({contract.family}, {contract.mode})"],
            provenance=Provenance.capture(contract.provenance.text, compiler="study contract",
                                          seed=contract.provenance.seed))

    @classmethod
    def from_problem_spec(cls, spec: Any, *, title: str = "") -> EngineeringProblem:
        """The elicitation draft (``pinneapple_problemdesign.ProblemSpec``), migrated.

        A draft is free text: constraints, equations, boundary conditions and assumptions with no units, no
        relation and no page. This builds the version 0 document those fields are and hands it to
        :meth:`migrate`, so the draft path and the migration path are the same code, and every line arrives as an
        unresolved requirement instead of a bound nobody measured.
        """
        physics = getattr(spec, "physics", None)
        validation = getattr(spec, "validation", None)
        assumptions = getattr(spec, "assumptions", ()) or ()
        draft: dict[str, Any] = {
            "schema": SCHEMA_ID, "schema_version": 0,
            "title": title or getattr(spec, "title", ""),
            "goal": getattr(spec, "goal", ""),
            "domain": getattr(spec, "domain_context", ""),
            "requirements": [
                {"id": f"CON-{i:03d}", "text": str(text), "kind": KIND_CONSTRAINT}
                for i, text in enumerate(getattr(physics, "constraints", ()) or (), start=1)
            ],
            "physics": {
                "equations": list(getattr(physics, "governing_equations", ()) or ()),
                "conditions": [
                    {"kind": "boundary", "where": f"boundary {i}", "text": str(text)}
                    for i, text in enumerate(getattr(physics, "boundary_conditions", ()) or (), start=1)
                ] + [
                    {"kind": "initial", "where": f"initial state {i}", "text": str(text)}
                    for i, text in enumerate(getattr(physics, "initial_conditions", ()) or (), start=1)
                ],
                "assumptions": [
                    {"text": getattr(a, "text", str(a)), "confidence": getattr(a, "confidence", None)}
                    for a in assumptions
                ],
            },
            "notes": [f"migrated from a problem-design draft of task_type "
                      f"{getattr(spec, 'task_type', 'other')!r}; no requirement carries a unit yet"],
            "provenance": Provenance.capture(getattr(spec, "goal", "") or getattr(spec, "title", ""),
                                             compiler="problemdesign").to_dict(),
        }
        criteria = str(getattr(validation, "acceptance_criteria", "") or "")
        if criteria.strip():
            draft["requirements"].append({"id": "ACC-001", "text": criteria, "kind": KIND_VERIFICATION})
        return cls.migrate(draft)

    # ------------------------------------------------------------------ adapter: text
    @classmethod
    def from_text(cls, text: str, *, document: str = "requirements", retrieved: str = "", page: int = 0,
                  title: str = "") -> EngineeringProblem:
        """Requirements read from text somebody else extracted -- a supplier's e-mail, a page of a standard.

        The only form parsed is one requirement per line::

            REQ-004  max  cold_face_temperature  90 degC  [§4.2, p. 7]  "the cold face shall stay below 90 degC"
            REQ-005  min  wall_thickness  12 mm  [§2.1]
            REQ-006  between  wall_thickness  12 mm  and  20 mm  [§2.2]
            REQ-007  the unit shall not be louder than the previous one  [§5]   -> unresolved

        ``relation`` accepts ``max``/``<=``/``at most``, ``min``/``>=``/``at least``, ``=``/``equals`` and
        ``between ... and ...``. The trailing ``[...]`` is the locator, the quoted words become the citation's
        ``quote``, and the hash of the whole text seals the page so the quote can be found again.

        What it does **not** do, and says instead of guessing: it does not read PDFs (extract the text first; the
        page argument and :meth:`Citation.of_page` are the hook), it does not read tables, it does not understand
        prose (a line without a relation and a bounded number with a unit becomes an unresolved requirement carrying
        the line), it does not read units spelled in words (``ninety degrees Celsius``), and it does not split a
        line that states two bounds. Every line it could not turn into a bound is reported in
        :attr:`notes` with the reason.
        """
        requirements: list[Requirement] = []
        notes: list[str] = []
        unresolved_n = 0
        citation = Citation.of_page(document, text, page=page, retrieved=retrieved)
        for number, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            try:
                requirements.append(_requirement_from_line(stripped, citation, line_number=number))
            except (ValueError, KeyError) as exc:
                unresolved_n += 1
                requirement_id = _leading_id(stripped) or f"TXT-{unresolved_n:03d}"
                taken = {r.requirement_id for r in requirements}
                if requirement_id in taken:
                    requirement_id = f"{requirement_id}-TXT"
                requirements.append(Requirement.unresolved(requirement_id, stripped, question=str(exc),
                                                           citations=(citation,)))
                notes.append(f"line {number}: not parsed into a bound ({exc}); kept as {requirement_id}")
        return cls(title=title or document, requirements=requirements, notes=notes,
                   provenance=Provenance.capture(text, compiler="text", seed=0))

    # ------------------------------------------------------------------ prose
    def report(self) -> str:
        """The document as Markdown: the requirements and their evidence, the conflicts, what is still open."""
        cov = self.coverage()
        lines = [f"# {self.title or 'Engineering problem'}", ""]
        if self.goal:
            lines += [self.goal, ""]
        lines += [f"Status: **{self.status}** -- {cov['requirements']} requirements, {cov['evidenced']} evidenced, "
                  f"{cov['unresolved']} unresolved, {cov['conflicts']} conflict(s), {cov['simulations']} "
                  f"simulation(s).", ""]
        lines += ["## Requirements", "",
                  "| id | status | kind | bound | source | evidence | artifact |",
                  "|---|---|---|---|---|---|---|"]
        for requirement in self.requirements:
            evidence = self.evidence_for(requirement.requirement_id)
            shown = "; ".join(f"{e.metric.name} = {e.metric.display()} "
                              f"({_verdict(e.satisfied)})" for e in evidence) or "--"
            artifacts = ", ".join(f"{t.artifact} ({self.simulation(t.simulation).artifact(t.artifact)})"
                                  if t.artifact else "none"
                                  for t in self.traces if t.requirement == requirement.requirement_id) or "--"
            source = "; ".join(c.text() for c in requirement.citations) or "uncited"
            bound = requirement.describe() if requirement.relation != RELATION_NONE else requirement.text
            lines.append(f"| {requirement.requirement_id} | {requirement.status} | {requirement.kind} | {bound} | "
                         f"{_cell(source)} | {_cell(shown)} | {_cell(artifacts)} |")
        conflicts = self.conflicts()
        if conflicts:
            lines += ["", "## Conflicts", ""] + [f"- **{c.kind}** ({c.left} / {c.right}): {c.message}"
                                                 for c in conflicts]
        if self.unresolved():
            lines += ["", "## Unresolved", ""] + [f"- {r.requirement_id}: {r.text} -- {r.question}"
                                                  for r in self.unresolved()]
        backward = [(t.artifact, self.simulation(t.simulation)) for t in self.traces if t.artifact]
        if backward:
            lines += ["", "## Artifact -> requirements", "", "| artifact | path | requirements |", "|---|---|---|"]
            seen: dict[str, list[str]] = {}
            for label in dict.fromkeys(label for label, _ in backward):
                seen.setdefault(label, [])
                for requirement in self.requirements_for_artifact(label):
                    if requirement.requirement_id not in seen[label]:
                        seen[label].append(requirement.requirement_id)
            for label, ids in seen.items():
                path = next(s.artifact(label) for s in self.simulations if label in s.artifacts)
                lines.append(f"| {label} | {path} | {', '.join(ids)} |")
        return "\n".join(lines)


# ============================================================================================== helpers
def _ladder_names() -> tuple[str, ...]:
    from .family import LADDER  # noqa: PLC0415 - the ladder lives with the family registry, imported on demand
    return tuple(LADDER)


def _rank(rung: str) -> int:
    """How much a rung's number is worth as evidence. The order ``StudyRun.qoi`` already uses."""
    return {"convergence": 3, "numerical": 2, "analytic": 1}.get(rung, 0)


def _rung_to_dict(rung: Rung) -> dict[str, Any]:
    """A rung without its availability: whether OpenFOAM is installed is a fact about the machine, not the document."""
    return {"name": rung.name, "label": rung.label, "method": rung.method, "modules": list(rung.modules),
            "executables": list(rung.executables), "label_pt": rung.label_pt, "method_pt": rung.method_pt}


def _rung_from_dict(data: Mapping[str, Any]) -> Rung:
    return Rung(name=str(data["name"]), label=str(data.get("label") or ""), method=str(data.get("method") or ""),
                modules=tuple(data.get("modules") or ()), executables=tuple(data.get("executables") or ()),
                label_pt=str(data.get("label_pt") or ""), method_pt=str(data.get("method_pt") or ""))


def _cell(text: str) -> str:
    return str(text).replace("|", "\\|")


def _verdict(satisfied: bool | None) -> str:
    return {True: "satisfied", False: "not satisfied", None: "undecidable"}[satisfied]


def _judge(requirement: Requirement, metric: Metric, simulation: Simulation) -> tuple[bool | None, str]:
    """Whether ``metric`` answers ``requirement``, and the sentence a reviewer reads."""
    where = f"{simulation.simulation_id} ({metric.source or 'reported'})"
    if not requirement.checkable:
        return None, (f"{requirement.requirement_id} is {requirement.status}: there is no bound for "
                      f"{metric.display()} to be compared with")
    if metric.value is None:
        return None, (f"{requirement.requirement_id}: {where} records {metric.name} as a verdict only "
                      f"({'passed' if metric.passed else 'failed' if metric.passed is False else 'not run'}), "
                      f"which does not answer {requirement.describe()}")
    if metric.dim != requirement.dim:
        return None, (f"{requirement.requirement_id} requires {requirement.describe()} "
                      f"({dim_str(requirement.dim or ())}) and {where} reports {metric.display()} "
                      f"({dim_str(metric.dim or ())}): the numbers are not comparable")
    satisfied = requirement.accepted(metric.si, tolerance=metric.tolerance)
    low, high = requirement.interval()
    gap = ""
    if satisfied is False and metric.si is not None:
        if low is not None and metric.si < low:
            gap = f", {_difference(low - metric.si, metric.unit)} below the lower bound"
        elif high is not None and metric.si > high:
            gap = f", {_difference(metric.si - high, metric.unit)} above the upper bound"
    return satisfied, (f"{requirement.requirement_id} requires {requirement.describe()}; {where} reports "
                       f"{metric.name} = {metric.display()}{gap}: "
                       f"{'satisfied' if satisfied else 'NOT satisfied'}")


def _difference(delta_si: float, unit: str) -> str:
    """A gap in the unit of the number it is a gap from: a difference has no offset, so 25 K reads 25 K."""
    try:
        return f"{_num(parse_unit(unit).from_si(delta_si, difference=True))} {unit}".strip()
    except (UnitError, ValueError):
        return _num(delta_si)


def _unit_of(bound: Bound | None) -> str:
    return "" if bound is None or bound.is_choice else bound.unit


def _sides(requirement: Requirement) -> tuple[Bound | None, Bound | None]:
    """The lower and upper bound of a requirement, as they were written."""
    if requirement.limit is None or requirement.limit.is_choice:
        return (None, None)
    if requirement.relation == RELATION_MIN:
        return (requirement.limit, None)
    if requirement.relation == RELATION_MAX:
        return (None, requirement.limit)
    if requirement.relation == RELATION_EQUALS:
        return (requirement.limit, requirement.limit)
    if requirement.relation == RELATION_BETWEEN and requirement.upper is not None \
            and not requirement.upper.is_choice:
        return (requirement.limit, requirement.upper)
    return (None, None)


_NUMBER = re.compile(r"[-+]?(?:\d+(?:[.,]\d+)?|\.\d+)(?:[eE][-+]?\d+)?")
_UNIT = re.compile(r"[\w°/^*.\-]+")
_LOCATOR = re.compile(r"\[([^\]]*)\]\s*$")
_QUOTE = re.compile(r"""["]([^"]*)["]\s*$|[']([^']*)[']\s*$""")
_RELATION = re.compile(
    r"^(?P<id>[A-Za-z][\w.:-]*)\s+"
    r"(?P<rel><=|>=|≤|≥|==|=|max|min|between|equals?|equal to|at most|at least|no more than|no less than)\s+"
    r"(?P<rest>.+)$", re.IGNORECASE)
_RELATION_NAMES = {"<=": RELATION_MAX, "≤": RELATION_MAX, "max": RELATION_MAX, "at most": RELATION_MAX,
                   "no more than": RELATION_MAX, ">=": RELATION_MIN, "≥": RELATION_MIN, "min": RELATION_MIN,
                   "at least": RELATION_MIN, "no less than": RELATION_MIN, "=": RELATION_EQUALS,
                   "==": RELATION_EQUALS, "equal": RELATION_EQUALS, "equals": RELATION_EQUALS,
                   "equal to": RELATION_EQUALS, "between": RELATION_BETWEEN}

#: An id, as opposed to the first word of a sentence: a prefix and a number somewhere in it (``REQ-003``,
#: ``ACC.2``, ``SR1``). A prose line that happens to start with "The" is not given the id "The".
_LEADING_ID = re.compile(r"^([A-Za-z][A-Za-z_.:-]*\d[\w.:-]*)\b")


def _leading_id(line: str) -> str:
    found = _LEADING_ID.match(line.strip())
    return found.group(1) if found is not None else ""


def _bound_from(text: str, *, name_required: bool = True) -> tuple[str, Bound]:
    """``cold_face_temperature 90 degC`` -> ``("cold_face_temperature", Bound(90, "degC"))``."""
    found = _NUMBER.search(text)
    if found is None:
        raise ValueError(f"no number in {text.strip()!r}")
    name = text[:found.start()].strip(" :,")
    if not name and name_required:
        raise ValueError(f"no quantity name before the number in {text.strip()!r}")
    rest = text[found.end():].strip()
    unit_match = _UNIT.match(rest)
    unit = unit_match.group(0) if unit_match else ""
    if not unit:
        raise ValueError(f"{name or text.strip()} = {found.group(0)} has no unit: a number without one cannot be "
                         f"checked")
    return name, Bound(float(found.group(0).replace(",", ".")), unit)


def _requirement_from_line(line: str, citation: Citation, *, line_number: int = 0) -> Requirement:
    """Parse one line of the text form documented on :meth:`EngineeringProblem.from_text`."""
    locator, quote = "", ""
    body = line
    match = _QUOTE.search(body)
    if match is not None:
        quote = match.group(1) if match.group(1) is not None else match.group(2)
        body = body[:match.start()].strip()
    match = _LOCATOR.search(body)
    if match is not None:
        locator = match.group(1).strip()
        body = body[:match.start()].strip()
    head = _RELATION.match(body)
    if head is None:
        raise ValueError(f"no requirement id, relation and value on line {line_number}: {line.strip()!r}")
    relation = _RELATION_NAMES[head.group("rel").lower()]
    rest = head.group("rest").strip()
    if relation == RELATION_BETWEEN:
        parts = re.split(r"\s+and\s+", rest, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) != 2:
            raise ValueError(f"'between' needs two bounds joined by 'and': {rest!r}")
        name, lower = _bound_from(parts[0])
        name_upper, upper = _bound_from(parts[1], name_required=False)
        if name_upper and name_upper != name:
            raise ValueError(f"'between' names two quantities ({name!r} and {name_upper!r})")
        limit, top = lower, upper
    else:
        name, limit = _bound_from(rest)
        top = None
    return Requirement(
        requirement_id=head.group("id"), text=quote or line, name=name, relation=relation, limit=limit, upper=top,
        citations=(Citation(citation.document, locator or citation.locator, quote or line, citation.retrieved,
                            citation.sha256),))


# ============================================================================================== version 0
def _migrate_v0(doc: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Version 0 -> version 1: free text requirements become explicit unresolved ones, never a guessed bound."""
    requirements = []
    for index, raw in enumerate(doc.get("requirements") or (), start=1):
        if isinstance(raw, str):
            raw = {"id": f"REQ-{index:03d}", "text": raw}
        requirement_id = str(raw.get("id") or f"REQ-{index:03d}")
        citations = tuple(Citation.from_dict(c) for c in raw.get("citations") or ())
        requirement = Requirement.unresolved(requirement_id, str(raw.get("text") or ""),
                                             kind=str(raw.get("kind") or KIND_PERFORMANCE),
                                             question="migrated from schema_version 0: the line has no unit, no "
                                                      "relation and no page, so nothing about it can be checked yet",
                                             citations=citations)
        requirements.append(requirement.to_dict())
    physics = dict(doc.get("physics") or {})
    migrated: dict[str, Any] = {
        "schema": SCHEMA_ID, "schema_version": SCHEMA_VERSION,
        "title": doc.get("title", ""), "goal": doc.get("goal", ""), "domain": doc.get("domain", ""),
        "requirements": requirements,
        "components": list(doc.get("components") or ()),
        "physics": {"equations": list(physics.get("equations") or ()),
                    "assumptions": list(physics.get("assumptions") or ()),
                    "limitations": list(physics.get("limitations") or ()),
                    "conditions": list(physics.get("conditions") or ())},
        "fidelity": [], "decisions": [], "simulations": [], "traces": [],
        "notes": list(doc.get("notes") or ()),
        "provenance": dict(doc.get("provenance") or {}),
    }
    return migrated, [f"v0 -> v1: {len(requirements)} free-text requirement(s) migrated with status "
                      f"'unresolved'; no bound was invented"]


# ============================================================================================== YAML helpers
def load(path: str | Path) -> EngineeringProblem:
    """Load an engineering problem from JSON or YAML (by suffix), migrating older versions on the way in."""
    return EngineeringProblem.read(str(path))


def dump(problem: EngineeringProblem, path: str | Path) -> str:
    return problem.write(str(path))


def simulations_from(runs: Iterable[Any]) -> list[Simulation]:
    """The evidence side of several study runs, in one call."""
    return [Simulation.from_run(run) for run in runs]
