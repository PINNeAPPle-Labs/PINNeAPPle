"""The engineering review record: a person looked at the evidence and said so (#1493, part of #1497).

Automated checks answer *is this data well formed*; they cannot answer *is this data right for the engineering
question*, because that is a judgement about the regime, the assumptions behind a boundary condition, and where the
answer is used. So approval is a **record**, not a flag:

* it names a **reviewer** and a **decision** -- there is no default and no auto-approve path, and nothing about the
  metrics can produce the reviewer;
* it is tied to the **evidence** it was given (the dataset digest and the digests of the reports), so approving one
  version of a dataset does not approve the next one;
* an exception has to name **which findings** it overrides, each with a reason -- "accept" without saying what it
  accepts is how a critical check disappears from a project;
* the store is **append-only and chained**: every record carries the digest of the previous one, so an edited or
  removed record is detected by :meth:`ReviewStore.verify` instead of being silently trusted.

The vocabulary is the one the repository already uses for operational evidence (``reviewer``, ``reviewed_at``,
``environment`` in ``pinneapple_llm/qa/levels.py``) rather than a second one.

>>> store = ReviewStore("/tmp/reviews.jsonl")                    # doctest: +SKIP
>>> rec = ReviewRecord(subject="sha256:ab...", decision="accept_exception", reviewer="A. Ribeiro",
...                    scope=[{"finding": "boundary_conditions.missing", "reason": "wall measured in test 42"}])
>>> store.save(rec).id[:12]                                      # doctest: +SKIP
'3f9c0a1b2d4e'
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DECISIONS = ("approve", "reject", "request_more_data", "accept_exception")


class ReviewError(ValueError):
    """The record cannot be built or saved: a missing reviewer, an unscoped exception, a broken chain."""


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def digest_of(obj: Any) -> str:
    """``sha256:`` digest of a canonical JSON dump -- the same convention the rest of the library uses."""
    return "sha256:" + hashlib.sha256(_canonical(obj).encode("utf-8")).hexdigest()


@dataclass
class ReviewRecord:
    """One decision about one subject, with the evidence that was in front of the reviewer.

    ``subject`` is the digest of what is reviewed (a dataset digest from :mod:`pinneapple_data.readiness`, a model id
    or a study reference). ``scope`` is required for ``accept_exception`` and must name findings; ``annotations``
    marks regions, fields or results as ``acceptable`` / ``suspect`` / ``incorrect``.
    """
    subject: str
    decision: str
    reviewer: str
    role: str = ""
    notes: str = ""
    scope: list[dict[str, str]] = field(default_factory=list)      # [{"finding": id, "reason": why}]
    annotations: list[dict[str, Any]] = field(default_factory=list)
    evidence_seen: list[str] = field(default_factory=list)         # digests of the reports shown
    checklist: dict[str, Any] = field(default_factory=dict)
    environment: dict[str, Any] = field(default_factory=dict)
    at: str = ""

    def __post_init__(self) -> None:
        if not str(self.reviewer).strip():
            raise ReviewError("a review record needs a reviewer: approval cannot be derived from the metrics")
        if self.decision not in DECISIONS:
            raise ReviewError(f"decision must be one of {DECISIONS}, got {self.decision!r}")
        if not str(self.subject).strip():
            raise ReviewError("a review record needs a subject (the digest of what is reviewed)")
        if self.decision == "accept_exception":
            if not self.scope:
                raise ReviewError("accept_exception has to name the findings it overrides")
            for item in self.scope:
                if not str(item.get("finding") or "").strip():
                    raise ReviewError("every accepted exception needs a finding id")
                if not str(item.get("reason") or "").strip():
                    raise ReviewError(f"exception on {item.get('finding')!r} needs a reason")
        elif self.scope:
            raise ReviewError(f"a '{self.decision}' decision does not override findings; use accept_exception")
        self.at = self.at or datetime.now(timezone.utc).isoformat(timespec="seconds")

    def overridden(self) -> list[str]:
        """The finding ids this record accepts."""
        return [str(item["finding"]) for item in self.scope]

    @property
    def id(self) -> str:
        body = asdict(self)
        body.pop("at", None)                       # the same decision saved twice is the same record
        return digest_of(body)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, **asdict(self)}

    def applies_to(self, subject: str) -> bool:
        """A record applies only to the evidence it was made against."""
        return self.subject == subject

    def accepts(self, finding_ids: Iterable[str]) -> list[str]:
        """Which of ``finding_ids`` this record covers -- empty when it covers none of them."""
        if self.decision == "approve":
            return list(finding_ids)
        return sorted(set(finding_ids) & set(self.overridden()))


class ReviewStore:
    """Append-only, chained store of :class:`ReviewRecord` on disk (one JSON object per line).

    Append-only means an edit is not offered: a new decision supersedes the old one and both stay readable. The chain
    makes the edit visible anyway -- every record holds the digest of the record before it, and
    :meth:`verify` recomputes the whole chain.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    # -- reading ----------------------------------------------------------------------------------------
    def records(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        out: list[dict[str, Any]] = []
        for i, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:                 # a broken line is evidence of tampering, not a crash
                raise ReviewError(f"{self.path.name}: line {i} is not JSON ({exc})") from exc
        return out

    def latest(self, subject: str) -> dict[str, Any] | None:
        found = [r for r in self.records() if r.get("subject") == subject]
        return found[-1] if found else None

    def decisions(self, subject: str) -> list[dict[str, Any]]:
        return [r for r in self.records() if r.get("subject") == subject]

    # -- writing ----------------------------------------------------------------------------------------
    def save(self, record: ReviewRecord) -> ReviewRecord:
        """Append the record. Saving the same decision twice is idempotent; it is never an edit."""
        existing = self.records()
        for row in existing:
            if row.get("id") == record.id:
                return record                          # idempotent: the same decision, already recorded
        # a different decision is a new record that supersedes the old one; both stay readable, and the chain makes
        # rewriting a saved line visible instead of silent
        payload = {**record.to_dict(), "prev": existing[-1]["id"] if existing else ""}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(_canonical(payload) + "\n")
        return record

    # -- integrity --------------------------------------------------------------------------------------
    def verify(self) -> list[str]:
        """Every problem with the chain. An empty list means the records are exactly the ones that were written."""
        problems: list[str] = []
        prev = ""
        for i, row in enumerate(self.records(), start=1):
            body = {k: v for k, v in row.items() if k not in ("id", "prev")}
            body.pop("at", None)
            if row.get("id") != digest_of(body):
                problems.append(f"record {i} does not match its own id: it was altered after saving")
            if row.get("prev", "") != prev:
                problems.append(f"record {i} points at {row.get('prev')!r}, the previous record is {prev!r}")
            prev = row.get("id", "")
        return problems

    def __len__(self) -> int:
        return len(self.records())


def approval_for(store: ReviewStore | None, subject: str, finding_ids: Sequence[str], *,
                 required: bool = True) -> dict[str, Any]:
    """The review that lets ``finding_ids`` through for ``subject``, or a refusal.

    Returns ``{"approved": bool, "record": id | None, "reviewer": ..., "accepted": [...], "missing": [...]}``; the gate
    in :func:`pinneapple_data.readiness.require` turns it into an exception.
    """
    ids = list(finding_ids)
    out: dict[str, Any] = {"approved": False, "record": None, "reviewer": "", "accepted": [], "missing": ids}
    if store is None:
        return out
    for row in reversed(store.decisions(subject)):
        if row.get("decision") not in ("approve", "accept_exception"):
            continue
        accepted = ids if row["decision"] == "approve" else sorted(set(ids) & set(
            str(item.get("finding")) for item in row.get("scope") or ()))
        if set(ids) <= set(accepted):
            out.update({"approved": True, "record": row.get("id"), "reviewer": row.get("reviewer") or "",
                        "accepted": accepted, "missing": []})
            return out
        out.update({"record": row.get("id"), "reviewer": row.get("reviewer") or "", "accepted": accepted,
                    "missing": sorted(set(ids) - set(accepted))})
        if required:
            return out
    return out


# ── annotations against a real mesh ───────────────────────────────────────────────────────────────────────────
ANNOTATION_STATUSES = ("acceptable", "suspect", "incorrect")


def annotations_problems(record: ReviewRecord) -> list[str]:
    """What is structurally wrong with the record's annotations, with no mesh needed.

    An annotation marks a *place* in the answer. ``{"region": {"cells": [...]}}`` is the only region shape this
    module knows how to check, and it exists because the failure it prevents is real: a reviewer writes "the model is
    wrong around the seat" against indices that the remesh has since renumbered, and the note then points at nothing
    while still reading as evidence.
    """
    problems: list[str] = []
    for position, note in enumerate(record.annotations or ()):
        if not isinstance(note, dict):
            problems.append(f"annotation {position} is not an object")
            continue
        target = str(note.get("finding") or note.get("target") or note.get("check_id") or "").strip()
        if not target:
            problems.append(f"annotation {position} names no finding or region")
        status = str(note.get("status") or "").strip()
        if status not in ANNOTATION_STATUSES:
            problems.append(f"annotation {position} ({target or '?'}) has status {status!r}, which is not one of "
                            f"{ANNOTATION_STATUSES}")
        elif status != "acceptable" and not str(note.get("note") or "").strip():
            problems.append(f"annotation {position} ({target}) is marked {status} with no note")
        region = note.get("region")
        if region is not None and not isinstance(region, dict):
            problems.append(f"annotation {position} ({target}) has a region that is not an object")
        if isinstance(region, dict) and "cells" in region and not isinstance(region["cells"], (list, tuple)):
            problems.append(f"annotation {position} ({target}) names cells as "
                            f"{type(region['cells']).__name__}, not a list")
    return problems


def validate_annotations(record: ReviewRecord, mesh: Any) -> list[str]:
    """Every structural problem plus whether each annotated region points at a cell the mesh actually has.

    ``mesh`` may be an object with ``n_cells`` (or ``num_cells``), a mapping with ``n_cells``, or a sequence of valid
    cell indices. A region that names cell ``17`` of a mesh with twelve cells is the thing this catches.
    """
    problems = annotations_problems(record)
    valid = _cell_universe(mesh)
    if valid is None:
        problems.append("the mesh does not say how many cells it has (n_cells/num_cells), so no annotated region "
                        "can be checked against it")
        return problems
    for position, note in enumerate(record.annotations or ()):
        if not isinstance(note, dict):
            continue
        region = note.get("region")
        if not isinstance(region, dict) or "cells" not in region:
            continue
        target = note.get("finding") or note.get("target") or f"annotation {position}"
        outside = [c for c in region["cells"] if not _cell_ok(c, valid)]
        if outside:
            problems.append(f"{target} points at cell(s) {outside[:5]} that this mesh does not have "
                            f"({getattr(valid, 'n_cells', len(valid))} cells)")
    return problems


def require_valid_annotations(record: ReviewRecord, mesh: Any) -> None:
    """Raise :class:`ReviewError` unless every annotation lands on a real cell."""
    problems = validate_annotations(record, mesh)
    if problems:
        raise ReviewError("; ".join(problems))


def _cell_universe(mesh: Any) -> Any:
    if mesh is None:
        return None
    for attribute in ("n_cells", "num_cells"):
        count = getattr(mesh, attribute, None)
        if isinstance(count, int):
            return range(count)
    if isinstance(mesh, (list, tuple, set, range)):
        return mesh
    try:
        import numpy as np

        if isinstance(mesh, np.ndarray):
            return range(int(mesh.size)) if mesh.ndim == 1 else None
    except Exception:                                            # noqa: BLE001 - absence is the answer
        return None
    if isinstance(mesh, dict):
        count = mesh.get("n_cells") or mesh.get("num_cells")
        return range(int(count)) if count else None
    return None


def _cell_ok(cell: Any, valid: Any) -> bool:
    try:
        index = int(cell)
    except (TypeError, ValueError):
        return False
    return index in valid if hasattr(valid, "__contains__") else False


# ── the section a model card and an evidence report carry ────────────────────────────────────────────────────
def render_section(records: ReviewRecord | Sequence[ReviewRecord], *, title: str = "Engineering review") -> str:
    """The Markdown section for a model card, kept visibly apart from the automated verdicts.

    The heading and the first paragraph exist to stop the one confusion this whole module is about: a reader taking
    "an engineer approved this" for "the checks passed", or the reverse.
    """
    items = [records] if isinstance(records, ReviewRecord) else list(records)
    if not items:
        return (f"## {title}\n\n_No engineer has reviewed this artifact._ The automated checks say what they measured; "
                "nothing says the artifact was accepted for a decision.\n")
    lines = [f"## {title}", "",
             "This section records a person's decision. It is **not** a verification and does not replace the "
             "automated checks; it says that someone read them and accepted the artifact for a purpose.", ""]
    for record in items:
        who = f"{record.reviewer}, {record.role}" if record.role else record.reviewer
        lines.append(f"### {record.decision.replace('_', ' ')} — {who}")
        lines.append("")
        lines.append(f"_{record.at}_ · subject `{record.subject[:20]}`")
        if record.evidence_seen:
            lines.append("")
            lines.append("evidence seen: " + ", ".join(f"`{str(d)[:20]}`" for d in record.evidence_seen))
        if record.scope:
            lines.append("")
            lines.append("**Overridden:**")
            for item in record.scope:
                lines.append(f"- `{item.get('finding')}` — {item.get('reason')}")
        if record.annotations:
            lines.append("")
            lines.append("**Judged regions:**")
            for note in record.annotations:
                target = note.get("finding") or note.get("target") or "?"
                region = note.get("region")
                where = f" at {region}" if region else ""
                tail = f" — {note['note']}" if note.get("note") else ""
                lines.append(f"- `{target}`{where}: {note.get('status', '?')}{tail}")
        if record.checklist:
            lines.append("")
            lines.append("**Checklist:**")
            for item, reply in sorted(record.checklist.items()):
                lines.append(f"- {item}: {reply}")
        if record.notes:
            lines.append("")
            lines.append(f"> {record.notes}")
        lines.append("")
    return "\n".join(lines)


def render_html_section(records: Iterable[ReviewRecord | Mapping[str, Any]], *,
                        title: str = "Engineering review") -> str:
    """The same section as HTML, for :func:`pinneapple_veriphysics.evidence_package.render_html`.

    Accepts records or the dicts a report carries, so the report does not have to reconstruct the objects.
    """
    import html as _html

    e = _html.escape
    items = [r if isinstance(r, Mapping) else r.to_dict() for r in records]
    if not items:
        return (f"<h2>{e(title)}</h2><p class='notrun'>No engineer has reviewed this artifact. The automated checks "
                "say what they measured; nothing says it was accepted for a decision.</p>")
    out = [f"<h2>{e(title)}</h2>",
           "<p>This section records a person's decision. It is <b>not</b> a verification and does not replace the "
           "tests above; it says that someone read them and accepted the artifact for a purpose.</p>"]
    for row in items:
        who = f"{row.get('reviewer', '')}, {row['role']}" if row.get("role") else str(row.get("reviewer", ""))
        out.append(f"<h3>{e(str(row.get('decision', '')).replace('_', ' '))} "
                   f"<span class='muted'>— {e(who)}</span></h3>")
        out.append(f"<p class='muted'>{e(str(row.get('at', '')))} · subject <code>{e(str(row.get('subject', ''))[:24])}"
                   "</code></p>")
        if row.get("evidence_seen"):
            out.append("<p class='muted'>evidence seen: "
                       + ", ".join(f"<code>{e(str(d)[:24])}</code>" for d in row["evidence_seen"]) + "</p>")
        if row.get("scope"):
            out.append("<ul>" + "".join(
                f"<li><code>{e(str(i.get('finding')))}</code> — {e(str(i.get('reason')))}</li>"
                for i in row["scope"]) + "</ul>")
        if row.get("annotations"):
            out.append("<ul>" + "".join(
                f"<li><code>{e(str(i.get('finding') or i.get('target') or '?'))}</code>"
                f"{' at ' + e(str(i.get('region'))) if i.get('region') else ''}: {e(str(i.get('status')))}"
                f"{' — ' + e(str(i.get('note'))) if i.get('note') else ''}</li>"
                for i in row["annotations"]) + "</ul>")
        if row.get("notes"):
            out.append(f"<blockquote>{e(str(row['notes']))}</blockquote>")
    return "\n".join(out)
