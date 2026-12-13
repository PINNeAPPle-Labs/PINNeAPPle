"""A narrative that cannot alter the evidence it describes.

Every report in this repository mixes two kinds of sentence: what was **measured** and what someone
**wrote about** what was measured. The first is a record — a number with a source and a verdict. The second
is prose, and prose drifts: a value gets rounded up, a "not run" becomes "passed", a metric from a different
run is quoted because it reads better. Nothing in a report builder stops any of that, because a builder
renders strings.

So the two are kept apart. :class:`Evidence` is the record and is frozen. :class:`Narrative` is prose plus
the names of the claims it talks about. :func:`check` compares them, and it compares them the only way that
catches drift: **every number in the prose must be a number in the record**, and every approval word in the
prose must be backed by a claim whose verdict is ``pass``. :func:`render` then writes the record from the
record — not from the prose — so a narrative can add interpretation and cannot change a figure.

    >>> from pinneapple_tools.reporting.evidence_bound import Claim, Evidence, Narrative, check
    >>> evidence = Evidence({"mae": Claim("mae", 0.043, unit="K", source="run-17", verdict="pass")})
    >>> check(Narrative("The model reached an MAE of 0.043 K.", cites=("mae",)), evidence)
    []
    >>> check(Narrative("The model reached an MAE of 0.031 K.", cites=("mae",)), evidence)
    ['the narrative states 0.031, which is not in the evidence (closest claim: mae = 0.043)']

What it does not do: it does not judge whether the prose is *good*, and it cannot stop a narrative from
omitting a claim. Omission is a different failure and needs a different check — :func:`unmentioned` names
the claims a narrative never refers to, so a reader can decide whether that was deliberate.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

#: The verdicts a claim can carry. ``not_run`` and ``blocked`` are not failures; they are the absence of a
#: result, and prose that turns either into approval is the failure this module exists to catch.
VERDICTS: tuple[str, ...] = ("pass", "fail", "not_run", "blocked", "informational")

#: Words that assert a result. Each needs a claim behind it.
APPROVAL_WORDS: tuple[str, ...] = (
    "validated", "verified", "passes", "passed", "approved", "converged", "accurate", "correct",
)
REJECTION_WORDS: tuple[str, ...] = ("fails", "failed", "rejected", "diverged")

#: A number as prose writes it: optional sign, thousands separators, decimals, an exponent, a percent sign.
_NUMBER = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?%?")


class NarrativeAltersEvidence(ValueError):
    """The prose and the record disagree, and the record is the one that is true."""


@dataclass(frozen=True)
class Claim:
    """One measured fact: what it is, what it was, where it came from, and how it ended."""

    name: str
    value: float | str | bool
    unit: str = ""
    source: str = ""
    verdict: str = "informational"

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("a claim needs a name: an unnamed number cannot be cited or checked")
        if self.verdict not in VERDICTS:
            raise ValueError(f"verdict must be one of {', '.join(VERDICTS)}; got {self.verdict!r}")
        if self.verdict in ("pass", "fail") and not self.source:
            raise ValueError(
                f"claim {self.name!r} carries the verdict {self.verdict!r} with no source; a verdict "
                "without a record of where it came from is an assertion"
            )

    @property
    def numeric(self) -> float | None:
        if isinstance(self.value, bool):
            return None
        if isinstance(self.value, (int, float)):
            return float(self.value)
        return None

    def describe(self) -> str:
        unit = f" {self.unit}" if self.unit else ""
        source = f" [{self.source}]" if self.source else ""
        return f"{self.name} = {self.value}{unit} ({self.verdict}){source}"


@dataclass(frozen=True)
class Evidence:
    """The record. Frozen, because a record that can be edited after the fact is not one."""

    claims: Mapping[str, Claim] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for key, claim in self.claims.items():
            if key != claim.name:
                raise ValueError(f"claim {claim.name!r} is filed under {key!r}; the name is the key")

    def numbers(self) -> set[float]:
        """Every numeric value in the record, in the form prose might quote it."""
        values: set[float] = set()
        for claim in self.claims.values():
            number = claim.numeric
            if number is None:
                continue
            values.add(number)
            values.add(number * 100.0)  # a fraction quoted as a percentage
            values.add(number / 100.0)  # a percentage quoted as a fraction
        return values

    def verdicts(self) -> set[str]:
        return {claim.verdict for claim in self.claims.values()}

    def table(self) -> list[dict[str, str]]:
        """The record as rows, generated from the record and never from the prose."""
        return [
            {"claim": c.name, "value": str(c.value), "unit": c.unit, "verdict": c.verdict, "source": c.source}
            for c in sorted(self.claims.values(), key=lambda c: c.name)
        ]


@dataclass(frozen=True)
class Narrative:
    """Prose, plus the names of the claims it is talking about."""

    text: str
    cites: tuple[str, ...] = ()

    def numbers(self) -> list[float]:
        """Every number the prose states, with thousands separators and percent signs resolved."""
        found: list[float] = []
        for match in _NUMBER.finditer(self.text):
            token = match.group(0)
            percent = token.endswith("%")
            try:
                value = float(token.rstrip("%").replace(",", ""))
            except ValueError:  # pragma: no cover - the pattern only matches parseable numbers
                continue
            found.append(value if not percent else value)
        return found

    def words(self) -> set[str]:
        return set(re.findall(r"[a-z]+", self.text.lower()))


def check(narrative: Narrative, evidence: Evidence, *, tolerance: float = 1e-9) -> list[str]:
    """Everything the prose asserts that the record does not support. Empty is the only acceptable answer."""
    problems: list[str] = []

    for name in narrative.cites:
        if name not in evidence.claims:
            problems.append(
                f"the narrative cites {name!r}, which is not in the evidence "
                f"(it has {sorted(evidence.claims) or 'nothing'})"
            )

    known = evidence.numbers()
    for stated in narrative.numbers():
        if not any(abs(stated - value) <= tolerance * max(1.0, abs(value)) for value in known):
            closest = _closest(stated, evidence)
            problems.append(
                f"the narrative states {stated:g}, which is not in the evidence "
                f"(closest claim: {closest})"
            )

    words = narrative.words()
    verdicts = evidence.verdicts()
    if words & set(APPROVAL_WORDS) and "pass" not in verdicts:
        problems.append(
            f"the narrative asserts a result ({', '.join(sorted(words & set(APPROVAL_WORDS)))}) and no claim "
            f"in the evidence passed (verdicts: {sorted(verdicts) or 'none'})"
        )
    if words & set(REJECTION_WORDS) and "fail" not in verdicts:
        problems.append(
            f"the narrative asserts a failure ({', '.join(sorted(words & set(REJECTION_WORDS)))}) and no "
            f"claim in the evidence failed (verdicts: {sorted(verdicts) or 'none'})"
        )
    return problems


def require(narrative: Narrative, evidence: Evidence, *, tolerance: float = 1e-9) -> None:
    """The same check, as a refusal: the caller cannot render a report that disagrees with its record."""
    problems = check(narrative, evidence, tolerance=tolerance)
    if problems:
        raise NarrativeAltersEvidence(
            "the narrative and the evidence disagree:\n  - " + "\n  - ".join(problems)
        )


def unmentioned(narrative: Narrative, evidence: Evidence) -> list[str]:
    """Claims the prose never refers to — not an error, but a reader should know what was left out."""
    words = narrative.words()
    return sorted(
        name
        for name in evidence.claims
        if name not in narrative.cites and not re.search(rf"\b{re.escape(name)}\b", narrative.text)
        and name.lower() not in words
    )


def render(narrative: Narrative, evidence: Evidence, *, require_agreement: bool = True) -> str:
    """The narrative followed by the record, the record generated from the record.

    This is the whole mechanism: the table under the prose is built from :class:`Evidence`, so no sentence
    above it can change a figure. ``require_agreement`` defaults to true, because a report that renders
    without checking is the case this module was written for.
    """
    if require_agreement:
        require(narrative, evidence)
    rows = evidence.table()
    width = max((len(row["claim"]) for row in rows), default=5)
    lines = [narrative.text.strip(), "", "Evidence", "--------"]
    for row in rows:
        unit = f" {row['unit']}" if row["unit"] else ""
        source = f"  [{row['source']}]" if row["source"] else ""
        lines.append(f"{row['claim']:<{width}}  {row['value']}{unit}  ({row['verdict']}){source}")
    return "\n".join(lines)


def _closest(stated: float, evidence: Evidence) -> str:
    candidates: Iterable[Claim] = (c for c in evidence.claims.values() if c.numeric is not None)
    best = min(candidates, key=lambda c: abs(float(c.numeric) - stated), default=None)
    return best.describe() if best is not None else "none"
