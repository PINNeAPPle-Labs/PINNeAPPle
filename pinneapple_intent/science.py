"""Text to science: reproduce the numbers a source states, and say so when they do not agree (#1862).

`mode="science"` used to be recognised and refused, because there was no literature stage. This is that stage, built on
the one rule the rest of the capability follows: **the model plans and proposes, deterministic components check and
execute.** Nothing here quotes a number from a language model. A claim is read from a source with the character span
it came from, the value that reproduces it comes from a call into this library, and the decision says which is which.

    from pinneapple_intent import science

    src = science.Source.from_path("paper.txt")
    contract = science.compile_reproduction("reproduce the Nusselt number of 3.66 for fully developed "
                                           "laminar flow in a circular tube at constant wall temperature", src)
    run = science.run_reproduction(contract, out_dir="runs/nusselt")
    run.decision            # 'APPROVED' only when every claim was checked and agreed

What is checked, in the order a reader would ask:

* the span still holds the quote (``quote == text[start:end]``) — a claim you cannot show is not a claim;
* the source is the one the record was made from (its sha256), on replay as well as on the first run;
* the claim is inside the library call's validity range — a reproduction outside the range the paper measured is
  reported as such, not counted as agreement;
* the assumptions agree (a number that matches while "fully developed" does not is a coincidence, and the report says
  so in those words);
* the value agrees inside the paper's own stated precision, with the difference reported even when it passes.

Everything the stage cannot do is a question, never a default: a claim missing its Reynolds number comes back as
``needs`` with the question, exactly as ``StudyContract.answer`` does for a slot.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import importlib
import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from pinneapple_design.intent.parse import find_quantities

__all__ = ["SCHEMA_REPRODUCTION", "SCHEMA_RUN", "Claim", "QuantitySpec", "Reproduction", "ReproductionContract",
           "ScienceError", "ScienceRun", "Source", "Span", "compile_reproduction", "read_claims", "registry",
           "replay", "reproduce", "run_reproduction"]

SCHEMA_SOURCE = "pinneapple.source/1"
SCHEMA_REPRODUCTION = "pinneapple.reproduction/1"
SCHEMA_RUN = "pinneapple.reproduction.run/1"

#: A sentence is the unit of reading. Periods inside numbers (``3.66``) and abbreviations do not split it.
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])|\n{2,}")

#: ``Re = 1000``, ``Re 1000``, ``Reynolds number of 1000``: the three ways the sources this reads write a condition.
_CONDITION = re.compile(r"\b(?P<name>Re|Pr|Ra|Nu|f|Ma|Sc)\b\s*(?:number)?\s*(?:=|of|:|≈|~)?\s*"
                        r"(?P<value>[-+]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?)", re.IGNORECASE)


class ScienceError(RuntimeError):
    """The reproduction cannot be built, or its record no longer matches the source it names."""


# ------------------------------------------------------------------------------------------------------- source
@dataclass(frozen=True)
class Span:
    """Where a claim was read: a source, a page, and two character offsets into its text."""

    source_id: str
    page: int
    start: int
    end: int
    quote: str

    def holds(self, text: str) -> bool:
        """Whether the span still contains exactly the quote — the check that makes a citation a citation."""
        return text[self.start:self.end] == self.quote

    def to_dict(self) -> dict[str, Any]:
        return {"source_id": self.source_id, "page": self.page, "start": self.start, "end": self.end,
                "quote": self.quote}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Span:
        return cls(str(d["source_id"]), int(d["page"]), int(d["start"]), int(d["end"]), str(d["quote"]))


@dataclass(frozen=True)
class Source:
    """A document read into text, with the hash that identifies it and the page boundaries of the extraction."""

    id: str
    name: str
    text: str
    pages: tuple[tuple[int, int, int], ...] = ()      # (page, start, end)

    @classmethod
    def from_text(cls, text: str, name: str = "source.txt") -> Source:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return cls(id=digest, name=name, text=text,
                   pages=() if not text else ((1, 0, len(text)),))

    @classmethod
    def from_path(cls, path: str | Path) -> Source:
        """A text file as it is; a PDF through ``pypdf`` when it is installed (``pip install pypdf``)."""
        p = Path(path)
        if not p.is_file():
            raise ScienceError(f"{p} is not a file")
        if p.suffix.lower() == ".pdf":
            try:
                from pypdf import PdfReader  # type: ignore
            except ImportError as exc:                            # pragma: no cover - optional dependency
                raise ScienceError("reading a PDF needs pypdf: pip install pypdf") from exc
            parts: list[str] = []
            pages: list[tuple[int, int, int]] = []
            for number, page in enumerate(PdfReader(str(p)).pages, start=1):
                start = sum(len(x) for x in parts)
                text = page.extract_text() or ""
                parts.append(text + "\n")
                pages.append((number, start, start + len(text)))
            return cls(id=hashlib.sha256("".join(parts).encode("utf-8")).hexdigest(), name=p.name,
                       text="".join(parts), pages=tuple(pages))
        text = p.read_text(encoding="utf-8", errors="replace")
        source = cls.from_text(text, name=p.name)
        return replace(source, id=hashlib.sha256(p.read_bytes()).hexdigest())

    def page_of(self, offset: int) -> int:
        for page, start, end in self.pages:
            if start <= offset < end:
                return page
        return self.pages[0][0] if self.pages else 1

    def span(self, start: int, end: int) -> Span:
        return Span(source_id=self.id, page=self.page_of(start), start=start, end=end, quote=self.text[start:end])

    def to_dict(self) -> dict[str, Any]:
        return {"schema": SCHEMA_SOURCE, "id": self.id, "name": self.name, "pages": len(self.pages),
                "characters": len(self.text)}


# -------------------------------------------------------------------------------------------------------- claims
@dataclass(frozen=True)
class Claim:
    """A number a source states, about a quantity this library can compute, with the span it was read from."""

    quantity: str
    value: float
    unit: str
    conditions: Mapping[str, float] = field(default_factory=dict)
    assumptions: tuple[str, ...] = ()
    span: Span | None = None
    relation: str = "equals"                      # equals | bounded_by | scales_as
    tolerance: float = 0.0

    @property
    def cited(self) -> bool:
        return self.span is not None

    def to_dict(self) -> dict[str, Any]:
        return {"quantity": self.quantity, "value": self.value, "unit": self.unit,
                "conditions": dict(self.conditions), "assumptions": list(self.assumptions),
                "span": self.span.to_dict() if self.span else None, "relation": self.relation,
                "tolerance": self.tolerance}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Claim:
        return cls(quantity=str(d["quantity"]), value=float(d["value"]), unit=str(d.get("unit", "")),
                   conditions={k: float(v) for k, v in (d.get("conditions") or {}).items()},
                   assumptions=tuple(d.get("assumptions") or ()),
                   span=Span.from_dict(d["span"]) if d.get("span") else None,
                   relation=str(d.get("relation", "equals")), tolerance=float(d.get("tolerance", 0.0)))


def _tolerance_from(quote: str) -> float:
    """The precision the source itself states: half a unit in the last digit of the number it printed."""
    m = re.search(r"[-+]?\d+(?:[.,](\d+))?", quote)
    if not m:
        return 0.0
    decimals = len(m.group(1)) if m.group(1) else 0
    return 0.5 * 10 ** (-decimals)


# ------------------------------------------------------------------------------------------------------ registry
def _pipe(*path: str) -> str:
    return ".".join(path)


@dataclass(frozen=True)
class QuantitySpec:
    """Which call in this library computes a quantity, where it is valid, and what it assumes.

    The validity domain belongs to the entry, as the issue asks: ``validity`` answers whether the arguments the source
    states are inside the range the call was measured over, and ``validity_note`` says it in words for the report.
    """

    name: str
    keywords: tuple[str, ...]
    unit: str
    module: str
    call: str
    requires: Mapping[str, tuple[str, ...]]      # argument -> the words a source may use for it
    assumptions: tuple[str, ...]
    validity: Callable[[Mapping[str, float]], bool] | None = None
    validity_note: str = ""
    reference: str = ""
    extract: Callable[[Any], float] | None = None

    def evaluate(self, arguments: Mapping[str, float]) -> float:
        function = getattr(importlib.import_module(self.module), self.call)
        out = function(**{k: arguments[k] for k in self.requires})
        return self.extract(out) if self.extract else float(out)

    def to_dict(self) -> dict[str, Any]:
        return {"quantity": self.name, "unit": self.unit, "call": f"{self.module}.{self.call}",
                "requires": sorted(self.requires), "assumptions": list(self.assumptions),
                "validity": self.validity_note, "reference": self.reference}


_SPECS: dict[str, QuantitySpec] = {}


def register(spec: QuantitySpec) -> QuantitySpec:
    """Add a quantity to the registry a source can be read against. Returns the spec, so it reads as a definition."""
    _SPECS[spec.name] = spec
    return spec


def registry() -> dict[str, QuantitySpec]:
    """The quantities a claim can be about, by name."""
    if not _SPECS:
        _builtin()
    return dict(_SPECS)


def _builtin() -> None:
    from pinneapple_physics.closed_form import heat_exchanger, pipe_flow

    register(QuantitySpec(
        name="friction_factor",
        keywords=("friction factor", "friction coefficient", "darcy friction factor"),
        unit="",
        module=pipe_flow.__name__, call="laminar",
        requires={"Re": ("Re", "reynolds number", "reynolds")},
        assumptions=("laminar", "fully developed"),
        validity=lambda a: a["Re"] < 2300,
        validity_note="f = 64/Re holds for Re < 2300 (laminar limit)",
        reference="Hagen-Poiseuille, White eq. 6.49",
    ))
    register(QuantitySpec(
        name="nusselt_number",
        keywords=("nusselt number", "nusselt"),
        unit="",
        module=heat_exchanger.__name__, call="gnielinski",
        requires={"re": ("Re", "reynolds number", "reynolds"), "pr": ("Pr", "prandtl number", "prandtl")},
        assumptions=("laminar", "fully developed", "constant wall temperature", "circular tube"),
        validity=lambda a: a["re"] < 2300,
        validity_note="Nu = 3.66 is the fully developed laminar value for a circular tube at constant wall "
                      "temperature; for constant heat flux it is 4.36, and this call does not compute that case",
        reference="Gnielinski, Incropera 6th ed. eq. 8.53",
        extract=lambda out: float(out["nu"]),
    ))


# --------------------------------------------------------------------------------------------------- the reader
def _sentences(text: str) -> Iterable[tuple[int, str]]:
    position = 0
    for part in _SENTENCE.split(text):
        if not part:
            continue
        start = text.find(part, position)
        if start < 0:                                    # pragma: no cover - defensive
            start = position
        position = start + len(part)
        yield start, part


def _quantity_of(sentence: str) -> QuantitySpec | None:
    low = sentence.lower()
    for spec in registry().values():
        if any(word in low for word in spec.keywords):
            return spec
    return None


def _conditions(sentence: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for m in _CONDITION.finditer(sentence):
        try:
            out.setdefault(m.group("name"), float(m.group("value").replace(",", ".")))
        except ValueError:                               # pragma: no cover - the regex guarantees a number
            continue
    return out


def _arguments(spec: QuantitySpec, conditions: Mapping[str, float]) -> dict[str, float]:
    """Map the names a source uses onto the argument names the call takes (``Re`` -> ``re``)."""
    out: dict[str, float] = {}
    for argument, words in spec.requires.items():
        for word in (argument, *words):
            if word in conditions:
                out[argument] = conditions[word]
                break
        else:
            for word in (argument.lower(), *(w.lower() for w in words)):
                if word in {k.lower() for k in conditions}:
                    out[argument] = next(v for k, v in conditions.items() if k.lower() == word)
                    break
    return out


def read_claims(source: Source, *, text: str | None = None) -> list[Claim]:
    """The claims a source states that this library can compute, each with the span it was read from.

    Deterministic and deliberately narrow: a sentence becomes a claim only when it names a quantity the registry knows
    and prints a number for it. Everything else in the document is left alone — which is why the count of claims is
    small and honest rather than a summary of the paper.
    """
    body = source.text if text is None else text
    claims: list[Claim] = []
    for start, sentence in _sentences(body):
        spec = _quantity_of(sentence)
        if spec is None:
            continue
        for mention in find_quantities(sentence):
            if mention.unit and mention.unit != spec.unit:
                continue                                  # ``3.66 K`` is not a Nusselt number
            absolute = source.span(start + mention.start, start + mention.end)
            claims.append(Claim(
                quantity=spec.name, value=float(mention.value), unit=spec.unit,
                conditions=_conditions(sentence),
                assumptions=tuple(a for a in spec.assumptions if a in sentence.lower()),
                span=absolute, tolerance=_tolerance_from(mention.quote)))
            break                                         # the first number after the name is the one it states
    return claims


# --------------------------------------------------------------------------------------------- the reproduction
@dataclass(frozen=True)
class Reproduction:
    """One claim, the call that reproduced it, and the difference the report prints either way."""

    claim: Claim
    call: str = ""
    reproduced: float | None = None
    difference: float | None = None
    within: bool | None = None
    status: str = "checked"        # checked | needs | out_of_validity | assumption_mismatch | not_run
    question: str = ""
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"claim": self.claim.to_dict(), "call": self.call, "reproduced": self.reproduced,
                "difference": self.difference, "within": self.within, "status": self.status,
                "question": self.question, "note": self.note}


@dataclass(frozen=True)
class ReproductionContract:
    """What is being reproduced, from which source, and under which reading of it. JSON, addressable, replayable."""

    text: str
    source: Source
    claims: tuple[Claim, ...]
    status: str = "READY"                 # READY | NEEDS_ANSWER | UNSUPPORTED
    questions: tuple[str, ...] = ()
    issues: tuple[str, ...] = ()
    created_at: str = ""
    id: str = ""

    def __post_init__(self) -> None:
        if not self.created_at:
            object.__setattr__(self, "created_at", _dt.datetime.now().isoformat(timespec="seconds"))
        if not self.id:
            payload = json.dumps({"text": self.text, "source": self.source.id,
                                  "claims": [c.to_dict() for c in self.claims]}, sort_keys=True, default=str)
            object.__setattr__(self, "id", hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16])

    def to_dict(self) -> dict[str, Any]:
        return {"schema": SCHEMA_REPRODUCTION, "id": self.id, "status": self.status, "request": self.text,
                "source": self.source.to_dict(), "claims": [c.to_dict() for c in self.claims],
                "questions": list(self.questions), "issues": list(self.issues), "created_at": self.created_at}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], source: Source) -> ReproductionContract:
        if d.get("schema") != SCHEMA_REPRODUCTION:
            raise ScienceError(f"schema {d.get('schema')!r}, expected {SCHEMA_REPRODUCTION!r}")
        return cls(text=str(d.get("request", "")), source=source,
                   claims=tuple(Claim.from_dict(c) for c in d.get("claims") or ()),
                   status=str(d.get("status", "READY")), questions=tuple(d.get("questions") or ()),
                   issues=tuple(d.get("issues") or ()), created_at=str(d.get("created_at", "")),
                   id=str(d.get("id", "")))


def compile_reproduction(text: str, source: Source | str | Path, *,
                         claims: Sequence[Claim] | None = None) -> ReproductionContract:
    """Read the claims out of ``source`` and build the contract. No claim, no contract: the status says which.

    The request narrows the reading when it names a quantity ("reproduce the Nusselt number"): a source usually states
    several numbers this library can compute, and reproducing the one that was asked for is not the same claim as
    reproducing the paper. A request that names none keeps them all, and the report shows which is which.
    """
    source = source if isinstance(source, Source) else Source.from_path(source)
    found = list(claims) if claims is not None else read_claims(source)
    asked = {name for name, spec in registry().items() if any(w in text.lower() for w in spec.keywords)}
    if asked:
        found = [c for c in found if c.quantity in asked]
    questions: list[str] = []
    issues: list[str] = []
    for claim in found:
        if not claim.cited:
            issues.append(f"{claim.quantity}: the claim carries no span, so it cannot be shown")
            continue
        if not claim.span.holds(source.text):
            issues.append(f"{claim.quantity}: the span does not hold its quote — the source changed after reading")
        spec = registry().get(claim.quantity)
        if spec is None:
            issues.append(f"{claim.quantity}: no call in this library computes it")
            continue
        for argument, words in spec.requires.items():
            if argument not in _arguments(spec, claim.conditions):
                named = words[1] if len(words) > 1 else words[0]
                questions.append(f"what is the {named} the source states for the {claim.quantity} claim at "
                                 f"characters {claim.span.start}-{claim.span.end}?")
    if not found:
        issues.append("no number this library can compute was read from the source")
        status = "UNSUPPORTED"
    elif issues:
        status = "UNSUPPORTED"
    elif questions:
        status = "NEEDS_ANSWER"
    else:
        status = "READY"
    return ReproductionContract(text=text, source=source, claims=tuple(found), status=status,
                                questions=tuple(questions), issues=tuple(issues))


def reproduce(contract: ReproductionContract) -> list[Reproduction]:
    """Run every claim through its call. A missing condition is a question; a value outside the range is not agreement."""
    out: list[Reproduction] = []
    for claim in contract.claims:
        spec = registry().get(claim.quantity)
        if spec is None:
            out.append(Reproduction(claim, status="not_run", note="no call in this library computes it"))
            continue
        arguments = _arguments(spec, claim.conditions)
        missing = [w[0] for k, w in spec.requires.items() if k not in arguments]
        if missing:
            out.append(Reproduction(claim, call=_pipe(spec.module, spec.call), status="needs",
                                    question=f"the source does not state {', '.join(missing)}"))
            continue
        if spec.validity is not None and not spec.validity(arguments):
            out.append(Reproduction(claim, call=_pipe(spec.module, spec.call), status="out_of_validity",
                                    note=spec.validity_note))
            continue
        missing_assumptions = [a for a in spec.assumptions if a not in claim.assumptions]
        value = spec.evaluate(arguments)
        difference = value - claim.value
        within = abs(difference) <= claim.tolerance if claim.tolerance else abs(difference) == 0.0
        status = "assumption_mismatch" if missing_assumptions else "checked"
        note = (f"the call assumes {', '.join(missing_assumptions)}, which the sentence does not state: a number that "
                f"matches while the assumptions do not is a coincidence") if missing_assumptions else ""
        out.append(Reproduction(claim, call=_pipe(spec.module, spec.call), reproduced=value,
                                difference=difference, within=within, status=status, note=note))
    return out


# ---------------------------------------------------------------------------------------------------- the run
@dataclass
class ScienceRun:
    """A reproduction executed, with the source beside it so the record can be replayed and re-checked."""

    contract: ReproductionContract
    reproductions: list[Reproduction]
    trust: Any = None
    out_dir: Path | None = None
    files: dict[str, str] = field(default_factory=dict)
    wall_s: float = 0.0

    @property
    def decision(self) -> str:
        return str(getattr(self.trust, "decisao", "") or "")

    def to_dict(self) -> dict[str, Any]:
        return {"schema": SCHEMA_RUN, "contract": self.contract.to_dict(),
                "reproductions": [r.to_dict() for r in self.reproductions],
                "trust": self.trust.to_dict() if self.trust is not None else None,
                "decision": self.decision, "wall_s": self.wall_s, "files": dict(self.files)}

    def report_markdown(self) -> str:
        c = self.contract
        lines = ["# Reproduction report", "", f"- **Request:** {c.text}", f"- **Source:** `{c.source.name}` "
                 f"(sha256 `{c.source.id[:16]}…`)", f"- **Claims read:** {len(c.claims)}",
                 f"- **Decision:** {self.decision}", ""]
        lines += ["| quantity | the source states | this library computes | difference | tolerance | status |",
                  "|---|---|---|---|---|---|"]
        for r in self.reproductions:
            value = "—" if r.reproduced is None else f"{r.reproduced:.6g}"
            diff = "—" if r.difference is None else f"{r.difference:+.3g}"
            lines.append(f"| {r.claim.quantity} | {r.claim.value:g} | {value} | {diff} | "
                         f"±{r.claim.tolerance:g} | {r.status} |")
        if c.questions:
            lines += ["", "## Questions the source does not answer", ""] + [f"- {q}" for q in c.questions]
        if c.issues:
            lines += ["", "## What could not be read", ""] + [f"- {i}" for i in c.issues]
        notes = [r.note for r in self.reproductions if r.note]
        if notes:
            lines += ["", "## Notes", ""] + [f"- {n}" for n in notes]
        lines += ["", "Every number above is either a span of the source or the return of the call named in "
                      "`call`; none of them was written by a model."]
        return "\n".join(lines) + "\n"

    def write(self, out_dir: str | Path) -> dict[str, str]:
        folder = Path(out_dir)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "source.txt").write_text(self.contract.source.text, encoding="utf-8")
        (folder / "contract.json").write_text(self.contract.to_json(), encoding="utf-8")
        (folder / "run.json").write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str),
                                         encoding="utf-8")
        (folder / "report.md").write_text(self.report_markdown(), encoding="utf-8")
        if self.trust is not None:
            (folder / "trust.md").write_text(self.trust.to_markdown(), encoding="utf-8")
        self.out_dir = folder
        self.files = {name: str(folder / name) for name in
                      ("source.txt", "contract.json", "run.json", "report.md", "trust.md")
                      if (folder / name).exists()}
        return self.files


def _trust(run: ScienceRun) -> Any:
    """The library's own decision, fed by the span, the validity and the agreement of every claim."""
    from pinneapple_analysis.trust.trust_report import (
        CONTRADICTS,
        NOT_RUN,
        SUPPORTS,
        Check,
        TrustReport,
    )

    checks: list[Check] = []
    for r in run.reproductions:
        name = f"{r.claim.quantity} at {r.call or 'no call'}"
        if r.status == "checked":
            checks.append(Check(name=name, status=SUPPORTS if r.within else CONTRADICTS,
                                critical=True, value=r.difference, limit=r.claim.tolerance,
                                reason=("the value agrees inside the source's own precision" if r.within else
                                        "the value does not agree inside the source's own precision")))
        elif r.status == "needs":
            checks.append(Check(name=name, status=NOT_RUN, reason=r.question))
        elif r.status == "out_of_validity":
            checks.append(Check(name=name, status=NOT_RUN,
                                reason=f"outside the range this call was measured over: {r.note}"))
        elif r.status == "assumption_mismatch":
            checks.append(Check(name=name, status=CONTRADICTS, critical=True, reason=r.note))
        else:
            checks.append(Check(name=name, status=NOT_RUN, reason=r.note or r.question or "not run"))
    for claim in run.contract.claims:
        if claim.span is not None:
            holds = claim.span.holds(run.contract.source.text)
            checks.append(Check(name=f"span {claim.span.start}-{claim.span.end} holds its quote",
                                status=SUPPORTS if holds else CONTRADICTS, critical=True,
                                reason="the quote is the text at those offsets" if holds else
                                       "the source no longer holds that quote"))
    if not run.contract.claims:
        checks.append(Check(name="a claim was read", status=NOT_RUN,
                            reason="the reader found no number this library can reproduce"))
    return TrustReport(checks, model="pinneapple_intent.science",
                       details={"contract_id": run.contract.id, "source": run.contract.source.id,
                                "claims": len(run.contract.claims)})


def run_reproduction(contract: ReproductionContract, *, out_dir: str | Path | None = None) -> ScienceRun:
    """Reproduce the claims, decide, and (with ``out_dir``) write the record a replay needs."""
    import time

    if contract.status == "UNSUPPORTED":
        raise ScienceError("nothing in this source can be reproduced: " + "; ".join(contract.issues[:3]))
    started = time.perf_counter()
    run = ScienceRun(contract=contract, reproductions=reproduce(contract))
    run.trust = _trust(run)
    run.wall_s = time.perf_counter() - started
    if out_dir is not None:
        run.write(out_dir)
    return run


def replay(path: str | Path, *, out_dir: str | Path | None = None) -> dict[str, Any]:
    """Re-run a record and check it against the source it names. A different source is not a reproduction.

    The hash is checked **before** the claims are re-read: replaying against a document the record was not made from
    would produce a confident answer to a different question.
    """
    folder = Path(path)
    if folder.is_file():
        folder = folder.parent
    run_file = folder / "run.json"
    source_file = folder / "source.txt"
    if not run_file.is_file() or not source_file.is_file():
        raise ScienceError(f"{folder} is not a reproduction run: it needs run.json and source.txt")
    record = json.loads(run_file.read_text(encoding="utf-8"))
    text = source_file.read_text(encoding="utf-8")
    declared = (record.get("contract") or {}).get("source") or {}
    actual = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if declared.get("id") and declared["id"] != actual:
        raise ScienceError(f"the source does not match the record: expected sha256 {declared['id'][:16]}…, "
                           f"found {actual[:16]}… — a reproduction against a different document is not a "
                           "reproduction")
    source = Source(id=actual, name=str(declared.get("name", "source.txt")), text=text)
    contract = ReproductionContract.from_dict(record["contract"], source)
    fresh = run_reproduction(contract, out_dir=out_dir)
    before = {(r["claim"]["quantity"], r["claim"]["value"]) for r in record.get("reproductions") or []}
    after = {(r.claim.quantity, r.claim.value) for r in fresh.reproductions}
    differences = []
    if before != after:
        differences.append(f"the claims read differ: {sorted(before ^ after)}")
    if record.get("decision") and record["decision"] != fresh.decision:
        differences.append(f"the decision changed: {record['decision']} -> {fresh.decision}")
    return {"matches": not differences, "differences": differences, "decision": fresh.decision,
            "source": actual, "run": fresh.to_dict()}
