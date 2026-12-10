"""The review record where a reader meets it: the section a card carries, and annotations against a real mesh.

Two acceptance items of #1493 live here. The first is that a review has to be **rendered next to, and visibly
distinct from, the automated verdicts** -- the whole point of the record is that a reader can tell "the checks passed"
from "an engineer accepted this", and a report that blurs them is worse than no report. The second is that an
annotated region has to **point at real cells in the mesh it names**: a note against indices that the remesh has
renumbered still reads as evidence while pointing at nothing.
"""
from __future__ import annotations

import pytest

from pinneapple_data.review import (
    ANNOTATION_STATUSES,
    ReviewError,
    ReviewRecord,
    annotations_problems,
    render_html_section,
    render_section,
    require_valid_annotations,
    validate_annotations,
)
from pinneapple_veriphysics.evidence_package import render_html

DIGEST = "sha256:" + "b" * 64


def _record(**kw):
    body = {"subject": DIGEST, "decision": "approve", "reviewer": "A. Ribeiro", "role": "thermal lead",
            "evidence_seen": ["sha256:" + "1" * 64], "notes": "The outlet traverse is the only mixing-zone data."}
    body.update(kw)
    return ReviewRecord(**body)


class _Mesh:
    """The smallest thing that counts as a mesh here: it says how many cells it has."""

    def __init__(self, n_cells: int) -> None:
        self.n_cells = n_cells


# ── the section ─────────────────────────────────────────────────────────────────────────────────────────────
def test_the_section_states_that_it_is_not_a_verification():
    """The one confusion this section exists to prevent, said in the section itself."""
    text = render_section(_record())
    assert "Engineering review" in text
    assert "**not** a verification" in text
    assert "does not replace the automated checks" in text


def test_the_section_names_the_reviewer_the_decision_and_the_evidence():
    text = render_section(_record())
    assert "approve" in text and "A. Ribeiro, thermal lead" in text
    assert "evidence seen" in text
    assert "outlet traverse" in text                       # the reasoning a reviewer would keep in an email


def test_an_empty_review_says_so_instead_of_rendering_nothing():
    text = render_section([])
    assert "No engineer has reviewed this artifact" in text


def test_a_scoped_exception_renders_the_finding_it_overrides():
    text = render_section(_record(decision="accept_exception",
                                  scope=[{"finding": "boundary_conditions.missing",
                                          "reason": "wall temperature measured in test 42"}]))
    assert "boundary_conditions.missing" in text and "test 42" in text


def test_the_html_section_escapes_the_free_text():
    """A reviewer's note is untrusted text that reaches a report somebody may open in a browser."""
    text = render_html_section([_record(notes="<script>alert(1)</script>")])
    assert "<script>" not in text and "&lt;script&gt;" in text


def test_the_html_section_accepts_the_plain_dicts_a_report_carries():
    text = render_html_section([_record().to_dict()])
    assert "A. Ribeiro" in text and "Engineering review" in text


def test_the_evidence_report_renders_the_review_section_after_the_tests():
    report = _minimal_report()
    report["reviews"] = [_record().to_dict()]
    html = render_html(report)
    assert "Engineering review" in html
    assert html.index("5. Tests and evidence") < html.index("Engineering review")


def test_the_evidence_report_without_a_review_says_nobody_reviewed_it():
    html = render_html(_minimal_report())
    assert "No engineer has reviewed this artifact" in html


# ── annotations ────────────────────────────────────────────────────────────────────────────────────────────
def test_an_annotation_status_must_be_one_of_the_three():
    problems = annotations_problems(_record(annotations=[{"finding": "wall", "status": "meh"}]))
    assert any("which is not one of" in p for p in problems)


def test_a_suspect_annotation_without_a_note_is_refused():
    problems = annotations_problems(_record(annotations=[{"finding": "seat", "status": "suspect"}]))
    assert any("marked suspect with no note" in p for p in problems)


def test_an_annotation_that_names_nothing_is_refused():
    problems = annotations_problems(_record(annotations=[{"status": "acceptable"}]))
    assert any("names no finding" in p for p in problems)


def test_an_annotated_region_pointing_at_a_cell_the_mesh_does_not_have_is_refused():
    record = _record(annotations=[{"finding": "seat", "status": "incorrect", "note": "curtain is 2 cells",
                                   "region": {"cells": [3, 17]}}])
    problems = validate_annotations(record, _Mesh(12))
    assert any("cell(s) [17]" in p for p in problems)
    with pytest.raises(ReviewError, match="does not have"):
        require_valid_annotations(record, _Mesh(12))


def test_an_annotated_region_inside_the_mesh_passes():
    record = _record(annotations=[{"finding": "seat", "status": "suspect", "note": "two cells across the gap",
                                   "region": {"cells": [3, 7]}}])
    assert validate_annotations(record, _Mesh(12)) == []
    require_valid_annotations(record, _Mesh(12))


def test_a_mesh_that_does_not_say_how_many_cells_it_has_cannot_clear_an_annotation():
    record = _record(annotations=[{"finding": "seat", "status": "acceptable", "region": {"cells": [0]}}])
    problems = validate_annotations(record, object())
    assert any("does not say how many cells" in p for p in problems)


def test_a_sequence_of_cell_indices_is_enough_to_check_against():
    record = _record(annotations=[{"finding": "seat", "status": "acceptable", "region": {"cells": [0, 5]}}])
    assert validate_annotations(record, range(6)) == []
    assert validate_annotations(record, [0, 1, 2])


def test_a_record_with_no_annotations_validates_against_any_mesh():
    require_valid_annotations(_record(), _Mesh(1))


def test_the_three_statuses_are_the_documented_ones():
    assert ANNOTATION_STATUSES == ("acceptable", "suspect", "incorrect")


# ── the report the tests render ───────────────────────────────────────────────────────────────────────────
def _minimal_report() -> dict:
    """The smallest report ``render_html`` accepts: the keys it reads, each with an empty or trivial body."""
    return {
        "title": "Report", "project": "p", "author": "a", "generated_at": "2026-01-01T00:00:00Z",
        "report_sha256": "0" * 64, "purpose": "", "methodology": "", "conditions": {},
        "comparison": [], "baseline": "", "candidate": "", "tests": [], "limitations": [],
        "references": [], "artifacts": [], "contracts": [], "configs": [],
        "test_counts": {"passed": 0, "failed": 0, "not run": 0},
    }
