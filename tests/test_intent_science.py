"""Text to science: a claim is read with its span, and the agreement is decided by the library, not by a model (#1862).

The acceptance case is the one the issue names: a published value this library can compute — the fully developed
laminar Nusselt number, the laminar friction factor — taken from a source with the character span it was read from,
reproduced by a real call, compared inside the source's own precision, and decided.

Every test here is about one of the ways that can be false: a span that no longer holds, a source that changed after
the record was made, a condition the source never states, a value outside the range the call was measured over, a
number that matches while the assumptions do not.
"""
from __future__ import annotations

import json

import pytest

from pinneapple_intent import science

PAPER = (
    "Laminar convection in a tube.\n\n"
    "The Nusselt number is 3.66 for fully developed laminar flow in a circular tube at constant wall temperature "
    "at Re = 1000 with Pr = 0.7.\n\n"
    "The Darcy friction factor is 0.064 for fully developed laminar flow at Re = 1000.\n"
)


def _source(text: str = PAPER) -> science.Source:
    return science.Source.from_text(text, "paper.txt")


def _contract(text: str = PAPER, request: str = "reproduce the Nusselt number"):
    return science.compile_reproduction(request, _source(text))


# ------------------------------------------------------------------------------------- reading with a citation
def test_a_claim_is_read_with_the_span_it_came_from():
    claims = {c.quantity: c for c in _contract().claims}
    assert set(claims) == {"nusselt_number"}, "the request names one quantity, so one claim is reproduced"
    claim = claims["nusselt_number"]
    assert claim.value == 3.66
    assert claim.span is not None and claim.span.holds(PAPER)
    assert claim.span.quote == "3.66"
    assert claim.span.page == 1


def test_the_tolerance_is_the_precision_the_source_printed():
    claim = next(iter(_contract().claims))
    assert claim.tolerance == pytest.approx(0.005), "3.66 states two decimals, so half a unit in the last one"


def test_a_request_that_names_no_quantity_reproduces_every_claim_it_can_read():
    contract = science.compile_reproduction("reproduce the paper", _source())
    assert {c.quantity for c in contract.claims} == {"nusselt_number", "friction_factor"}


def test_the_conditions_are_read_from_the_sentence_not_defaulted():
    claim = next(iter(_contract().claims))
    assert claim.conditions["Re"] == 1000 and claim.conditions["Pr"] == 0.7
    assert "constant wall temperature" in claim.assumptions


# -------------------------------------------------------------------------------------------- the reproduction
def test_the_reference_case_runs_end_to_end_and_is_approved():
    run = science.run_reproduction(_contract())
    assert run.decision == "APPROVED"
    reproduction = run.reproductions[0]
    assert reproduction.call.endswith("heat_exchanger.gnielinski")
    assert reproduction.reproduced == pytest.approx(3.66)
    assert reproduction.within and reproduction.status == "checked"


def test_a_value_that_disagrees_is_reported_with_the_difference_and_never_approved():
    text = PAPER.replace("Nusselt number is 3.66", "Nusselt number is 4.36")
    run = science.run_reproduction(_contract(text))
    reproduction = run.reproductions[0]
    assert not reproduction.within
    assert reproduction.difference == pytest.approx(-0.70, abs=1e-9)
    assert run.decision != "APPROVED"
    assert "4.36" in run.report_markdown() and "-0.7" in run.report_markdown()


def test_a_missing_condition_is_a_question_and_never_a_default():
    text = "The Nusselt number is 3.66 for fully developed laminar flow in a circular tube at constant wall " \
           "temperature.\n"
    contract = science.compile_reproduction("reproduce the Nusselt number", _source(text))
    assert contract.status == "NEEDS_ANSWER"
    assert any("prandtl" in q.lower() for q in contract.questions)
    run = science.run_reproduction(contract)
    assert run.reproductions[0].status == "needs"
    assert run.decision != "APPROVED", "a check that did not run never counts as passed"


def test_a_claim_outside_the_range_the_call_was_measured_over_is_not_agreement():
    text = "The Darcy friction factor is 0.03 for fully developed laminar flow at Re = 5000.\n"
    contract = science.compile_reproduction("reproduce the friction factor", _source(text))
    run = science.run_reproduction(contract)
    reproduction = run.reproductions[0]
    assert reproduction.status == "out_of_validity"
    assert reproduction.reproduced is None
    assert "2300" in reproduction.note
    assert run.decision != "APPROVED"


def test_a_number_that_matches_while_the_assumptions_do_not_is_called_a_coincidence():
    text = "The Nusselt number is 3.66 for laminar flow at Re = 1000 with Pr = 0.7.\n"
    run = science.run_reproduction(science.compile_reproduction("reproduce the Nusselt number", _source(text)))
    reproduction = run.reproductions[0]
    assert reproduction.status == "assumption_mismatch"
    assert reproduction.within, "the value itself agrees — which is exactly the trap"
    assert "coincidence" in reproduction.note
    assert run.decision != "APPROVED"


# -------------------------------------------------------------------------------------------------- integrity
def test_a_span_that_no_longer_holds_its_quote_is_refused_rather_than_run():
    """The source changed under the record: a claim you cannot show is not a claim, so nothing is claimed."""
    contract = _contract()
    claim = contract.claims[0]
    tampered = science.Source.from_text(PAPER.replace("3.66", "3.67"), "paper.txt")
    edited = science.compile_reproduction(contract.text, tampered, claims=[claim])
    assert any("does not hold its quote" in i for i in edited.issues)
    assert edited.status == "UNSUPPORTED"
    with pytest.raises(science.ScienceError, match="does not hold its quote"):
        science.run_reproduction(edited)


def test_replay_reproduces_the_decision_from_the_record(tmp_path):
    contract = _contract()
    run = science.run_reproduction(contract, out_dir=tmp_path / "run")
    assert raw_decision(run) == "APPROVED"
    result = science.replay(tmp_path / "run")
    assert result["matches"] and result["decision"] == "APPROVED"
    assert result["source"] == contract.source.id


def test_replay_against_a_different_document_refuses_instead_of_answering(tmp_path):
    science.run_reproduction(_contract(), out_dir=tmp_path / "run")
    (tmp_path / "run" / "source.txt").write_text(PAPER.replace("3.66", "3.75"), encoding="utf-8")
    with pytest.raises(science.ScienceError, match="sha256"):
        science.replay(tmp_path / "run")


def test_the_run_writes_the_source_the_contract_and_the_report(tmp_path):
    files = science.run_reproduction(_contract(), out_dir=tmp_path / "run").files
    for name in ("source.txt", "contract.json", "run.json", "report.md", "trust.md"):
        assert name in files, f"{name} is what a replay and a reader need"
    record = json.loads((tmp_path / "run" / "run.json").read_text(encoding="utf-8"))
    assert record["schema"] == science.SCHEMA_RUN
    assert record["contract"]["claims"][0]["span"]["quote"] == "3.66"


# -------------------------------------------------------------------------------------------------- the edges
def test_a_source_with_nothing_reproducible_says_so_instead_of_producing_an_empty_approval():
    contract = science.compile_reproduction("reproduce this", _source("The sample was annealed twice.\n"))
    assert contract.status == "UNSUPPORTED" and contract.claims == ()
    with pytest.raises(science.ScienceError):
        science.run_reproduction(contract)


def test_the_registry_names_a_real_call_and_its_validity_domain():
    specs = science.registry()
    assert {"friction_factor", "nusselt_number"} <= set(specs)
    nusselt = specs["nusselt_number"]
    assert nusselt.module.startswith("pinneapple_physics.closed_form")
    assert nusselt.validity({"re": 1000, "pr": 0.7}) and not nusselt.validity({"re": 5000, "pr": 0.7})
    assert "constant wall temperature" in nusselt.validity_note


def raw_decision(run) -> str:
    return run.decision
