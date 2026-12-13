"""A narrative cannot alter the evidence it describes, and DOCX is written without a dependency."""
from __future__ import annotations

import zipfile

import pytest

from pinneapple_tools.reporting.docx import Docx, read_text
from pinneapple_tools.reporting.evidence_bound import (
    VERDICTS,
    Claim,
    Evidence,
    Narrative,
    NarrativeAltersEvidence,
    check,
    render,
    require,
    unmentioned,
)


def _evidence():
    return Evidence(
        {
            "mae": Claim("mae", 0.043, unit="K", source="run-17", verdict="pass"),
            "coverage": Claim("coverage", 0.37, source="run-17", verdict="informational"),
            "cases": Claim("cases", 1200, source="suite", verdict="informational"),
            "residual": Claim("residual", -2.5e-3, unit="Pa", source="run-17", verdict="pass"),
        }
    )


# -- the record --------------------------------------------------------------
def test_a_claim_without_a_name_is_refused():
    with pytest.raises(ValueError, match="needs a name"):
        Claim("", 1.0)


def test_a_claim_with_an_unknown_verdict_is_refused():
    with pytest.raises(ValueError, match="verdict must be one of"):
        Claim("mae", 1.0, verdict="probably_fine")


def test_a_verdict_without_a_source_is_refused_as_an_assertion():
    with pytest.raises(ValueError, match="no source"):
        Claim("mae", 0.043, verdict="pass")


def test_a_claim_filed_under_a_different_name_is_refused():
    with pytest.raises(ValueError, match="filed under"):
        Evidence({"other": Claim("mae", 0.043)})


def test_the_record_reports_its_numbers_in_the_forms_prose_quotes_them():
    numbers = _evidence().numbers()
    assert 0.37 in numbers
    assert 37.0 in numbers, "a fraction must match the percentage prose writes"


def test_the_table_is_generated_from_the_record_and_sorted():
    rows = _evidence().table()
    assert [row["claim"] for row in rows] == ["cases", "coverage", "mae", "residual"]
    assert rows[2] == {"claim": "mae", "value": "0.043", "unit": "K", "verdict": "pass", "source": "run-17"}


def test_every_verdict_the_module_accepts_is_one_it_documents():
    assert set(VERDICTS) == {"pass", "fail", "not_run", "blocked", "informational"}


# -- the check ---------------------------------------------------------------
def test_a_narrative_that_quotes_the_record_is_accepted():
    assert check(Narrative("The model reached an MAE of 0.043 K.", cites=("mae",)), _evidence()) == []


def test_a_narrative_that_states_a_number_the_record_does_not_have_is_refused():
    problems = check(Narrative("The model reached an MAE of 0.031 K.", cites=("mae",)), _evidence())
    assert len(problems) == 1
    assert "0.031" in problems[0]
    assert "mae = 0.043" in problems[0], "a refusal that names no closest claim is not actionable"


def test_a_fraction_quoted_as_a_percentage_matches_the_record():
    assert check(Narrative("Coverage was 37%.", cites=("coverage",)), _evidence()) == []


def test_a_number_with_a_thousands_separator_matches_the_record():
    assert check(Narrative("The suite ran 1,200 cases.", cites=("cases",)), _evidence()) == []


def test_a_negative_number_in_scientific_notation_matches_the_record():
    assert check(Narrative("The residual was -2.5e-3 Pa.", cites=("residual",)), _evidence()) == []


def test_citing_a_claim_the_record_does_not_have_is_refused():
    problems = check(Narrative("See the run.", cites=("latency",)), _evidence())
    assert len(problems) == 1
    assert "latency" in problems[0] and "not in the evidence" in problems[0]


def test_an_approval_word_with_no_passing_claim_is_refused():
    evidence = Evidence({"mae": Claim("mae", 0.043, unit="K", verdict="not_run")})
    problems = check(Narrative("The model was validated at 0.043 K.", cites=("mae",)), evidence)
    assert len(problems) == 1
    assert "validated" in problems[0] and "not_run" in problems[0]


def test_an_approval_word_backed_by_a_passing_claim_is_accepted():
    assert check(Narrative("The model was validated at 0.043 K.", cites=("mae",)), _evidence()) == []


def test_a_failure_word_with_no_failing_claim_is_refused():
    problems = check(Narrative("The case failed.", cites=()), _evidence())
    assert len(problems) == 1
    assert "failed" in problems[0]


def test_a_failure_word_backed_by_a_failing_claim_is_accepted():
    evidence = Evidence({"mae": Claim("mae", 0.9, verdict="fail", source="run-18")})
    assert check(Narrative("The case failed at 0.9.", cites=("mae",)), evidence) == []


def test_require_raises_with_every_problem_listed():
    with pytest.raises(NarrativeAltersEvidence) as caught:
        require(Narrative("Validated at 0.031 K.", cites=("mae", "latency")), _evidence())
    message = str(caught.value)
    assert "0.031" in message
    assert "latency" in message


def test_unmentioned_names_what_the_prose_left_out():
    narrative = Narrative("The model reached an MAE of 0.043 K.", cites=("mae",))
    assert unmentioned(narrative, _evidence()) == ["cases", "coverage", "residual"]


# -- rendering ---------------------------------------------------------------
def test_render_writes_the_record_from_the_record():
    text = render(Narrative("The model reached an MAE of 0.043 K.", cites=("mae",)), _evidence())
    assert text.startswith("The model reached an MAE of 0.043 K.")
    assert "mae       0.043 K  (pass)  [run-17]" in text
    assert "residual  -0.0025 Pa  (pass)  [run-17]" in text


def test_render_refuses_a_narrative_that_disagrees_with_the_record():
    with pytest.raises(NarrativeAltersEvidence):
        render(Narrative("The model reached an MAE of 0.031 K.", cites=("mae",)), _evidence())


def test_render_can_be_asked_not_to_check_and_the_record_still_comes_from_the_record():
    text = render(
        Narrative("The model reached an MAE of 0.031 K.", cites=("mae",)), _evidence(), require_agreement=False
    )
    assert "0.031" in text, "the prose is the prose"
    assert "mae       0.043 K  (pass)" in text, "and the table is still the record"


# -- docx --------------------------------------------------------------------
def test_a_docx_is_a_zip_with_the_three_parts_word_needs(tmp_path):
    path = Docx(title="Verification").paragraph("Body.").build(tmp_path / "r.docx")
    with zipfile.ZipFile(path) as package:
        assert set(package.namelist()) == {"[Content_Types].xml", "_rels/.rels", "word/document.xml"}


def test_the_text_of_a_docx_reads_back(tmp_path):
    path = (
        Docx(title="Verification")
        .heading("Results", level=1)
        .paragraph("The model reached an MAE of 0.043 K.")
        .table([["claim", "value"], ["mae", "0.043"]])
        .build(tmp_path / "r.docx")
    )
    text = read_text(path)
    assert "Verification" in text
    assert "MAE of 0.043 K" in text
    assert "mae 0.043" in text


def test_xml_special_characters_are_escaped_so_word_opens_the_file(tmp_path):
    path = Docx().paragraph("a < b & c > d").build(tmp_path / "r.docx")
    with zipfile.ZipFile(path) as package:
        xml = package.read("word/document.xml").decode("utf-8")
    assert "&lt;" in xml and "&amp;" in xml and "&gt;" in xml
    assert "< b" not in xml


def test_a_ragged_table_is_refused():
    with pytest.raises(ValueError, match="same number of cells"):
        Docx().table([["a", "b"], ["c"]])


def test_an_empty_table_is_refused():
    with pytest.raises(ValueError, match="at least one row"):
        Docx().table([])


def test_an_unknown_heading_level_is_refused():
    with pytest.raises(ValueError, match="level must be one of"):
        Docx().heading("x", level=7)


def test_the_writer_names_what_it_does_not_produce():
    assert "images" in Docx.unsupported()
    assert "footnotes" in Docx.unsupported()


# -- the namespace -----------------------------------------------------------
def test_the_report_namespace_reaches_both_and_now_reports_docx_as_available():
    import pinneapple as pp

    assert pp.report.formats()["docx"]["available"] is True
    assert pp.report.Docx is Docx
    assert pp.report.Evidence is Evidence
    assert pp.report.check_narrative(Narrative("MAE 0.043 K.", cites=("mae",)), _evidence()) == []
