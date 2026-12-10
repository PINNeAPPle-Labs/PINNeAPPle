"""The case study says only what the record holds (#1458).

The acceptance line is one sentence long — every number in the text is found in the record — and that is what most of
this file checks, on the real record of ``examples/condensation_falsification``. The rest is the other half of it:
"What didn't" is never empty when a check failed or a round was rejected.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from pinneapple_tools.reports.case_study import (
    SECTIONS,
    CaseStudy,
    CaseStudyError,
    Evidence,
)

ROOT = Path(__file__).resolve().parent.parent
REAL = ROOT / "examples" / "condensation_falsification"


def _record(**over):
    record = {
        "schema": "pinneapple.experiment/1",
        "id": "toy/demo",
        "title": "Toy study",
        "description": "A record written by this test.",
        "domain": "heat transfer",
        "methods": ["finite volumes"],
        "metrics": [{"name": "error", "value": 0.017, "unit": "K", "how": "against the closed form"}],
        "checks": [{"name": "conservation", "passed": True, "detail": "within 1.2 % of the inlet flux"}],
        "files": {"figures": []},
        "status": "validated",
    }
    record.update(over)
    return record


# ---------------------------------------------------------------------------------------- the real record
def test_every_number_in_the_write_up_is_a_field_of_the_record():
    study = CaseStudy.from_folder(REAL)
    text = study.markdown()
    assert study.uncited_numbers(text) == [], "a sentence stated a number the record does not hold"
    assert all(study.evidence.has(c.path) for c in study.citations), "a citation points at a field that is not there"


def test_the_four_sections_are_the_ones_the_write_up_is_judged_by():
    study = CaseStudy.from_folder(REAL)
    assert tuple(study.sections) == SECTIONS
    text = study.markdown()
    for name in SECTIONS:
        assert f"## {name}" in text
    assert study.sections["Problem"], "the real record has a title and a description"
    assert study.sections["Outcome"], "the real record has three metrics"


def test_the_numbers_of_the_real_record_appear_with_their_path():
    study = CaseStudy.from_folder(REAL)
    record = json.loads((REAL / "experiment.json").read_text(encoding="utf-8"))
    first = record["metrics"][0]
    line = next(s for s in study.sections["Outcome"] if first["name"] in s)
    assert "[metrics[0].value]" in line
    assert str(int(first["value"])) in line


# ---------------------------------------------------------------------------------------- what didn't work
def test_a_failed_check_is_never_missing_from_what_did_not_work():
    record = _record(checks=[{"name": "conservation", "passed": True, "detail": "ok"},
                             {"name": "grid independence", "passed": False, "detail": "the coarse mesh is 4.1 % off"}])
    study = CaseStudy(record)
    body = "\n".join(study.sections["What worked, and what did not"])
    assert "grid independence" in body and "failed" in body
    assert "Every check in the record passed" not in body
    assert study.uncited_numbers(study.markdown()) == []


def test_a_record_whose_checks_all_passed_says_so_instead_of_implying_a_failure():
    study = CaseStudy(_record())
    body = "\n".join(study.sections["What worked, and what did not"])
    assert "Every check in the record passed" in body


def test_a_rejected_round_appears_even_when_every_check_passed():
    study = CaseStudy(_record(rejected=["the 3-D run, because the mesh did not converge"]))
    body = "\n".join(study.sections["What worked, and what did not"])
    assert "Rejected: the 3-D run" in body


def test_a_record_with_no_check_says_so_rather_than_inventing_one():
    study = CaseStudy(_record(checks=[]))
    body = "\n".join(study.sections["What worked, and what did not"])
    assert "holds no check" in body
    assert "passed" not in body.replace("holds no check", "")


def test_a_section_the_record_does_not_fill_says_so():
    study = CaseStudy({"id": "bare", "metrics": [], "checks": []})
    text = study.markdown()
    assert text.count("_Nothing in the record fills this section._") == 2      # Problem and Approach


# ---------------------------------------------------------------------------------------- the discipline itself
def test_a_number_the_record_does_not_hold_is_refused_at_render_time():
    study = CaseStudy(_record())
    study.sections["Outcome"].append("- **error**: 4.2 K, measured")
    with pytest.raises(CaseStudyError) as err:
        study.markdown()
    assert "4.2" in str(err.value)


def test_text_copied_from_the_record_keeps_its_numbers_without_a_citation_per_number():
    """A description or a check detail is quoted wholesale: its numbers came with the field, and are not claims."""
    study = CaseStudy(_record(description="Run at Re = 41000 on the 2-D section."))
    assert study.uncited_numbers(study.markdown()) == []


def test_every_cited_value_carries_the_path_it_came_from():
    study = CaseStudy(_record())
    assert {c.path for c in study.citations} >= {"metrics[0].value", "checks[0].passed", "status"}
    metric = next(c for c in study.citations if c.path == "metrics[0].value")
    assert metric.text == "0.017" and metric.numeric


# ---------------------------------------------------------------------------------------- the artefacts
def test_build_writes_markdown_and_html_even_when_no_browser_produces_a_pdf(tmp_path):
    study = CaseStudy.from_folder(REAL)
    written = study.build(tmp_path / "case", pdf=True)
    assert Path(written["markdown"]).is_file() and Path(written["html"]).is_file()
    assert written["pdf"] is None or Path(written["pdf"]).is_file()
    body = Path(written["markdown"]).read_text(encoding="utf-8")
    assert study.uncited_numbers(body) == []
    assert "Where each number comes from" in body


def test_the_evidence_index_addresses_leaves_not_branches():
    index = Evidence({"metrics": [{"value": 1.0}], "files": {"figures": []}})
    assert index.paths() == ["metrics[0].value"]
    assert "files.figures" not in index.paths()
    assert "1" in index.numbers()
