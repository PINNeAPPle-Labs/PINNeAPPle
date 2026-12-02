"""``pinneapple_llm.report_summary`` -- the plain-language section a report may carry.

Two rules make it safe to publish: every number in the prose must be a number of
the report, and the prose may not name a verdict the report does not have. What
fails is refused with its reason, never trimmed until it passes.
"""
from __future__ import annotations

import json

from pinneapple_analysis.trust.trust_report import Check, TrustReport
from pinneapple_llm import LLMAssist
from pinneapple_llm.report_summary import report_numbers, summarise

REPORT = {
    "modelo": "surrogate-v3",
    "decisao": "REJECT",
    "score": 0.48,
    "cobertura": 0.75,
    "motivos": ["resíduo: falhou"],
    "checagens": [
        {"name": "erro_relativo", "status": "contradicts", "critical": True, "value": 0.12, "limit": 0.05},
    ],
}


def says(text: str, next_action: str = ""):
    return LLMAssist(call=lambda prompt, system: json.dumps({"summary": text, "next_action": next_action}))


# --------------------------------------------------------------------------- reading numbers
def test_report_numbers_reads_every_depth():
    numbers = report_numbers({"a": 1, "b": {"c": [2.5]}, "d": "cobertura 60%", "e": True, "f": None})
    assert {1.0, 2.5, 60.0} <= numbers
    assert not any(isinstance(v, bool) for v in numbers)      # a flag is not a measured value


# --------------------------------------------------------------------------- accepted
def test_a_faithful_summary_is_accepted():
    out = summarise(says("O score ficou em 0.48 com cobertura de 0.75.", "Revisar o resíduo crítico."),
                    REPORT, verdict="REJECT")
    assert out.accepted, out.problems
    assert out.text.startswith("O score ficou em 0.48")


def test_a_percentage_written_from_a_fraction_is_the_same_number():
    out = summarise(says("A cobertura chegou a 75%."), REPORT, verdict="REJECT")
    assert out.accepted, out.problems


def test_rounding_at_the_precision_the_prose_used_is_allowed():
    out = summarise(says("O erro relativo foi de 0.1 contra um limite de 0.05."), REPORT, verdict="REJECT")
    assert out.accepted, out.problems


def test_naming_the_report_own_verdict_is_not_a_conflict():
    out = summarise(says("O resultado foi rejected pela checagem crítica de resíduo."), REPORT, verdict="REJECT")
    assert out.accepted, out.problems


# --------------------------------------------------------------------------- refused
def test_an_invented_number_is_refused():
    out = summarise(says("O score ficou em 0.92."), REPORT, verdict="REJECT")
    assert not out.accepted
    assert out.problems[0] == "numbers not found in the report: 0.92"


def test_a_contradicting_verdict_is_refused():
    out = summarise(says("O modelo foi approved para uso em produção."), REPORT, verdict="REJECT")
    assert not out.accepted
    assert "approved" in out.problems[0] and "REJECT" in out.problems[0]


def test_an_empty_summary_is_refused():
    out = summarise(says("   "), REPORT, verdict="REJECT")
    assert not out.accepted
    assert out.problems == ["the summary is empty"]


def test_a_refused_summary_renders_as_nothing():
    out = summarise(says("O score ficou em 0.99."), REPORT, verdict="REJECT")
    assert out.to_markdown() == ""


# --------------------------------------------------------------------------- the section
def test_the_section_carries_the_next_action_and_the_conversation():
    out = summarise(says("O score ficou em 0.48.", "Revisar o resíduo."), REPORT, verdict="REJECT")
    out.conversation_id = 42
    text = out.to_markdown()
    assert "## Model summary" in text
    assert "**Next action:** Revisar o resíduo." in text
    assert "#42" in text


# --------------------------------------------------------------------------- wiring
def test_the_trust_report_offers_the_summary_and_keeps_its_verdict():
    report = TrustReport(checks=[Check(name="erro", status="supports", critical=True, value=0.01, limit=0.05,
                                       source="test")])
    out = report.model_summary(says("A checagem de erro passou com 0.01 contra 0.05.", "Nada a fazer."))
    assert out.accepted, out.problems

    markdown = report.to_markdown(summary=out)
    assert markdown.count("## Model summary") == 1
    assert report.decisao == "APPROVED"              # the prose changed nothing


def test_the_trust_report_markdown_is_unchanged_without_a_summary():
    report = TrustReport(checks=[Check(name="erro", status="supports", critical=True, value=0.01, limit=0.05)])
    assert "Model summary" not in report.to_markdown()


def test_a_summary_that_flatters_a_rejected_report_is_refused_through_the_report():
    report = TrustReport(checks=[Check(name="erro", status="contradicts", critical=True, value=0.3, limit=0.05)])
    out = report.model_summary(says("Tudo dentro do esperado, score 0.95."))
    assert not out.accepted
    assert report.decisao == "REJECT"
