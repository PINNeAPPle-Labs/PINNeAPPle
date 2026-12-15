"""Case studies from the evidence record: Problem, Approach, What worked and what didn't, Outcome (#1458).

The record already holds what a project write-up needs — the request, the formulation, the methods, the checks and
their verdicts, the measured numbers with the way each one was measured, the figures and the verdict. A hand-written
case study drifts from it within a month; this module does not write a sentence it cannot point at.

Every number that appears in the text is a value read from the record and printed with the path it came from, and the
module refuses to render a number it cannot cite (:meth:`CaseStudy.uncited_numbers` is the check, and
:class:`CaseStudyError` is what a caller sees when a sentence would have required one).

    from pinneapple_tools.reports.case_study import case_study

    study = case_study.from_folder("examples/condensation_falsification")
    study.build("out/condensation")      # .md, .html and (with a browser) .pdf
    study.uncited_numbers(study.markdown())   # []

The record is the ``pinneapple.experiment/1`` manifest of :mod:`pinneapple_lab.manifest` — ``experiment.json``, a run
folder, or the dict produced by ``Manifest.from_flow_run`` — so an experiment and a flow run produce the same document.
"""
from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pinneapple_tools.reporting.datasheet import KPI, Datasheet, Table

__all__ = ["SCHEMA", "CaseStudy", "CaseStudyError", "Citation", "Evidence", "case_study", "render_markdown"]

SCHEMA = "pinneapple.case_study/1"

#: The four headings the write-up is judged by. They are not decoration: a section with nothing in it is a fact about
#: the record, and the document says so instead of inventing content.
SECTIONS = ("Problem", "Approach", "What worked, and what did not", "Outcome")

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
_CITATION = re.compile(r"\[(?:record:)?[A-Za-z0-9_.\[\]]+\]")
_LITERAL = re.compile(r"`[^`]*`")


class CaseStudyError(RuntimeError):
    """A sentence would have stated a number the record does not hold."""


def _fmt(value: Any) -> str:
    """One spelling per value, used both in the prose and in the citation set, so the two cannot disagree."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return str(value)
        if value.is_integer() and abs(value) < 1e15:
            return str(int(value))
        return f"{value:.6g}"
    return str(value)


@dataclass(frozen=True)
class Citation:
    """One number, the path it was read from, and the sentence it went into."""

    path: str
    value: Any
    text: str
    label: str = ""

    @property
    def numeric(self) -> bool:
        return isinstance(self.value, (int, float)) and not isinstance(self.value, bool)

    def render(self) -> str:
        """A measured number stands on its own; anything else (a hash, a status) is marked as a literal."""
        return f"{self.text} [{self.path}]" if self.numeric else f"`{self.text}` [{self.path}]"

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "value": self.value, "text": self.text, "label": self.label}


class Evidence:
    """Every leaf of the record, addressable by path (``metrics[2].value``, ``checks[0].passed``)."""

    def __init__(self, record: Mapping[str, Any]):
        self.record = dict(record)
        self._leaves: dict[str, Any] = {}
        self._walk(self.record, "")

    def _walk(self, node: Any, prefix: str) -> None:
        if isinstance(node, Mapping):
            for key, value in node.items():
                self._walk(value, f"{prefix}.{key}" if prefix else str(key))
        elif isinstance(node, (list, tuple)):
            for i, value in enumerate(node):
                self._walk(value, f"{prefix}[{i}]")
        else:
            if prefix:
                self._leaves[prefix] = node

    def paths(self) -> list[str]:
        return sorted(self._leaves)

    def has(self, path: str) -> bool:
        return path in self._leaves

    def value(self, path: str) -> Any:
        if path not in self._leaves:
            raise CaseStudyError(f"the record has no {path!r}; it holds {len(self._leaves)} leaves, "
                                 f"for example {self.paths()[:5]}")
        return self._leaves[path]

    def cite(self, path: str, label: str = "") -> Citation:
        value = self.value(path)
        return Citation(path=path, value=value, text=_fmt(value), label=label)

    def numbers(self) -> set[str]:
        """Every spelling of a number the record holds. The prose may use these and no others."""
        out: set[str] = set()
        for path in self._leaves:
            out.update(_NUMBER.findall(path))
            out.add(_fmt(self._leaves[path]))
        return out


class CaseStudy:
    """The four sections, built from one record, with every number carrying the path it came from."""

    def __init__(self, record: Mapping[str, Any], *, evidence: Evidence | None = None):
        self.record = dict(record)
        self.evidence = evidence or Evidence(self.record)
        self.citations: list[Citation] = []
        self.sections: dict[str, list[str]] = {name: [] for name in SECTIONS}
        self._quoted: list[str] = []
        self._build()

    # -- construction -----------------------------------------------------------------------------------------
    @classmethod
    def from_folder(cls, folder: str | os.PathLike[str]) -> CaseStudy:
        """From an example folder, a run folder or an ``experiment.json`` — whatever ``pinneapple_lab.manifest.load``
        accepts, which is the same record the Lab, the hub and the one-page report read."""
        from pinneapple_lab.manifest import load

        return cls(load(str(folder)).to_dict())

    @classmethod
    def from_json(cls, path: str | os.PathLike[str]) -> CaseStudy:
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def _say(self, section: str, sentence: str) -> None:
        if sentence.strip():
            self.sections[section].append(sentence.strip())

    def _literal(self, text: Any) -> str:
        """Text copied out of the record. Whatever number it contains came with the field, not from the write-up."""
        text = str(text).strip()
        if text:
            self._quoted.append(text)
        return text

    def _cite(self, section: str, template: str, path: str, label: str = "") -> None:
        """Write ``template.format(value=...)`` with the value read from ``path``, and record the citation."""
        citation = self.evidence.cite(path, label or path)
        self.citations.append(citation)
        self._say(section, f"{template.format(value=citation.render())}")

    def _build(self) -> None:
        r = self.record
        problem, approach, worked, outcome = SECTIONS

        # Problem ------------------------------------------------------------------------------------------
        if r.get("title"):
            self._say(problem, self._literal(r["title"]).rstrip(".") + ".")
        if r.get("description"):
            self._say(problem, self._literal(r["description"]))
        if r.get("domain"):
            self._say(problem, f"Domain: {self._literal(r['domain'])}.")
        request = r.get("request") or (r.get("params") or {}).get("request")
        if isinstance(request, str) and request.strip():
            self._say(problem, f'The request, in its own words: "{self._literal(request)}"')

        # Approach -----------------------------------------------------------------------------------------
        methods = [self._literal(m) for m in (r.get("methods") or [])]
        if methods:
            self._say(approach, "Methods, in the order the record lists them: " + ", ".join(methods) + ".")
        modules = [self._literal(m) for m in (r.get("modules") or [])]
        if modules:
            self._say(approach, "Modules: " + ", ".join(modules) + ".")
        scripts = [self._literal(s) for s in (r.get("scripts") or [])]
        if scripts:
            self._say(approach, "Reproduced by running " + ", ".join(f"`{s}`" for s in scripts) + ".")
        provenance = r.get("provenance") or {}
        if isinstance(provenance, Mapping) and provenance.get("commit"):
            self._cite(approach, "Commit {value}: the tree this record was produced from.",
                       "provenance.commit")

        # What worked, and what did not ---------------------------------------------------------------------
        checks = [c for c in (r.get("checks") or []) if isinstance(c, Mapping)]
        passed = [c for c in checks if c.get("passed") is True]
        failed = [c for c in checks if c.get("passed") is False]
        for i, check in enumerate(checks):
            if check.get("passed") is None:
                continue
            verdict = "passed" if check.get("passed") else "failed"
            detail = self._literal(check.get("detail") or "")
            line = f"- **{self._literal(check.get('name', 'check'))}** {verdict} [checks[{i}].passed]"
            if check.get("kind"):
                line += f" ({self._literal(check['kind'])})"
            if detail:
                line += f": {detail}"
            self.citations.append(Citation(path=f"checks[{i}].passed", value=check.get("passed"),
                                           text=_fmt(check.get("passed")), label=str(check.get("name", ""))))
            self.sections[worked].append(line)
        if checks and not failed:
            self._say(worked, "Every check in the record passed; nothing in it was rejected.")
        if checks and not passed:
            self._say(worked, "No check in the record passed — the write-up says so instead of calling it a success.")
        if not checks:
            self._say(worked, "The record holds no check, so this section says nothing about whether it worked.")

        rejected = [self._literal(x) for x in (r.get("rejected") or r.get("rejected_rounds") or [])]
        for item in rejected:
            self.sections[worked].append(f"- Rejected: {item}")

        # Outcome -------------------------------------------------------------------------------------------
        metrics = [m for m in (r.get("metrics") or []) if isinstance(m, Mapping)]
        for i, metric in enumerate(metrics):
            if "value" not in metric:
                continue
            citation = self.evidence.cite(f"metrics[{i}].value", str(metric.get("name", "")))
            self.citations.append(citation)
            unit = f" {self._literal(metric['unit'])}" if metric.get("unit") else ""
            how = f" — {self._literal(metric['how'])}" if metric.get("how") else ""
            self.sections[outcome].append(f"- **{self._literal(metric.get('name', 'metric'))}**: {citation.text}"
                                          f"{unit} [metrics[{i}].value]{how}")
        if not metrics:
            self._say(outcome, "The record holds no measured number, so there is no outcome to report.")
        if r.get("status"):
            self._cite(outcome, "Record status: {value}.", "status")

        limitations = [self._literal(x) for x in (r.get("limitations") or [])]
        for item in limitations:
            self.sections[outcome].append(f"- Limit stated by the record: {item}")

    # -- the discipline ---------------------------------------------------------------------------------------
    def uncited_numbers(self, text: str) -> list[str]:
        """The numbers in ``text`` that are not a value of the record. Empty is the only acceptable answer."""
        known = self.evidence.numbers()
        bare = _LITERAL.sub(" ", _CITATION.sub(" ", text))   # a cited path and a literal are not claims
        # Longest first: a short quoted word ("Picard", a check name) sits inside a long quoted sentence, and
        # replacing the short one first would break the sentence apart so its numbers leaked as claims.
        for quoted in sorted(self._quoted, key=len, reverse=True):
            bare = bare.replace(quoted, " ")
        return [n for n in _NUMBER.findall(bare) if n not in known]

    def _guard(self, text: str) -> str:
        uncited = self.uncited_numbers(text)
        if uncited:
            raise CaseStudyError(f"the write-up states {uncited[:5]}, which the record does not hold: cite the field "
                                 f"or drop the sentence")
        return text

    # -- rendering --------------------------------------------------------------------------------------------
    def markdown(self, path: str | os.PathLike[str] | None = None) -> str:
        title = str(self.record.get("title") or self.record.get("id") or "Case study")
        out = [f"# {title}", ""]
        for name in SECTIONS:
            out += [f"## {name}", ""]
            body = self.sections[name] or ["_Nothing in the record fills this section._"]
            out += body + [""]
        if self.citations:
            out += ["## Where each number comes from", "", "| value | field | label |", "|---|---|---|"]
            for c in self.citations:
                value_cell = c.text if c.numeric else f"`{c.text}`"
                label_cell = f"`{c.label}`" if c.label else ""
                out.append(f"| {value_cell} | `{c.path}` | {label_cell} |")
            out.append("")
        out += [f"_Generated from `{self.record.get('id', 'the record')}` by PINNeAPPle "
                f"(`{SCHEMA}`). Numbers carry the field they were read from; nothing here is retyped._", ""]
        doc = self._guard("\n".join(out))
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(doc, encoding="utf-8")
        return doc

    def datasheet(self) -> Datasheet:
        title = str(self.record.get("title") or self.record.get("id") or "Case study")
        sheet = Datasheet(title=title, eyebrow="Case study", subtitle=str(self.record.get("description") or ""),
                          footer_left=f"PINNeAPPle · {SCHEMA}")
        kpis = [KPI(label=str(c.label or c.path), value=c.text) for c in self.citations
                if c.path.startswith("metrics[")][:4]
        if kpis:
            sheet.kpis(kpis)
        for name in SECTIONS:
            section = sheet.section(name)
            body = self.sections[name] or ["Nothing in the record fills this section."]
            for line in body:
                if line.startswith("- "):
                    section.bullets([line[2:]])
                else:
                    section.p(line)
        if self.citations:
            sheet.section("Where each number comes from").table(Table(
                header=["value", "field", "label"],
                rows=[[c.text, f"`{c.path}`", c.label] for c in self.citations],
                caption="Read from the record, in the order the text uses them."))
        return sheet

    def build(self, out_dir: str | os.PathLike[str], *, pdf: bool = True,
              stem: str = "case_study") -> dict[str, str | None]:
        """Write ``.md``, ``.html`` and, when a browser is found, ``.pdf`` next to each other."""
        folder = Path(out_dir)
        folder.mkdir(parents=True, exist_ok=True)
        md = self.markdown(folder / f"{stem}.md")
        sheet = self.datasheet()
        html_path = folder / f"{stem}.html"
        sheet.to_html(str(html_path))
        pdf_path: str | None = None
        if pdf:
            pdf_path = sheet.to_pdf(str(folder / f"{stem}.pdf"), html_path=str(html_path))
        self._guard(md)
        return {"markdown": str(folder / f"{stem}.md"), "html": str(html_path), "pdf": pdf_path}

    def to_dict(self) -> dict[str, Any]:
        return {"schema": SCHEMA, "id": self.record.get("id"), "sections": self.sections,
                "citations": [c.to_dict() for c in self.citations]}


def case_study(record: Mapping[str, Any] | str | os.PathLike[str]) -> CaseStudy:
    """Build the write-up from a record dict, or from a folder / JSON file holding one."""
    if isinstance(record, (str, os.PathLike)):
        path = Path(record)
        return CaseStudy.from_json(path) if path.is_file() else CaseStudy.from_folder(path)
    return CaseStudy(record)


def render_markdown(record: Mapping[str, Any], path: str | os.PathLike[str] | None = None) -> str:
    """The Markdown of a record, for a caller that does not want the object."""
    return CaseStudy(record).markdown(path)
