"""``physical_units.infer_quantity`` with the model fallback (#545).

The keywords answer plant tags with low confidence, and a person reviews every
one of them. The fallback asks the model only at that point, and only among the
quantities measured in the unit's own dimension, so the answer cannot cross
dimensions. No server is needed: ``LLMAssist.call`` stands in for the model.
"""
from __future__ import annotations

import pytest

from pinneapple_data.physical_units import QUANTITIES, infer_quantity, parse_unit
from pinneapple_llm.assist import LLMAssist

BAR = parse_unit("bar")
CELSIUS = parse_unit("degC")


def answers(payload, *, record=None):
    """An assist whose model always answers ``payload`` (a dict, or a raw string)."""
    import json

    text = payload if isinstance(payload, str) else json.dumps(payload)

    def call(prompt, system):
        if record is not None:
            record.append(prompt)
        return text

    return LLMAssist(call=call)


# --------------------------------------------------------------------------- no model
def test_without_a_model_the_keywords_stand_unchanged():
    guess = infer_quantity("TT-101 PV", BAR)
    assert guess.quantity == "pressure"
    assert guess.confidence == 0.6
    assert guess.source == "rules"


def test_a_confident_rule_answer_is_not_asked_about():
    asked: list[str] = []
    guess = infer_quantity("TT-101 PV", CELSIUS, llm=answers({"quantity": "stress"}, record=asked))
    assert guess.quantity == "temperature"          # the unit has exactly one quantity
    assert guess.source == "rules"
    assert asked == []


def test_without_a_unit_there_is_no_dimension_to_check_and_nothing_is_asked():
    asked: list[str] = []
    guess = infer_quantity("something odd", None, llm=answers({"quantity": "pressure"}, record=asked))
    assert guess.source == "rules"
    assert asked == []


# --------------------------------------------------------------------------- the fallback
def test_an_ambiguous_unit_goes_to_the_model():
    guess = infer_quantity("SG-01 strain gauge rosette", BAR, llm=answers({"quantity": "stress"}))
    assert guess.quantity == "stress"
    assert guess.source == "llm"
    assert guess.confidence <= 0.6                   # capped: a model mapping is still reviewed
    assert "model chose stress" in guess.reason
    assert "pressure" in guess.alternatives


def test_the_prompt_offers_only_the_quantities_of_that_dimension():
    asked: list[str] = []
    infer_quantity("XA-7", BAR, llm=answers({"quantity": "stress"}, record=asked))
    assert len(asked) == 1
    assert "pressure" in asked[0] and "stress" in asked[0]
    assert "temperature" not in asked[0]


def test_a_quantity_from_another_dimension_is_refused_and_the_rules_stand():
    guess = infer_quantity("XA-7", BAR, llm=answers({"quantity": "temperature"}))
    assert guess.quantity == "pressure"              # the rule answer, not the model's
    assert guess.source == "rules"


def test_a_quantity_the_catalogue_does_not_know_is_refused():
    guess = infer_quantity("XA-7", BAR, llm=answers({"quantity": "vibes"}))
    assert guess.quantity == "pressure"
    assert guess.source == "rules"


def test_an_answer_that_is_not_json_leaves_the_rules_in_place():
    guess = infer_quantity("XA-7", BAR, llm=answers("I am not sure."))
    assert guess.quantity == "pressure"
    assert guess.source == "rules"


def test_an_omitted_key_leaves_the_rules_in_place():
    guess = infer_quantity("XA-7", BAR, llm=answers({"note": "nothing fits"}))
    assert guess.quantity == "pressure"
    assert guess.source == "rules"


def test_the_difference_marker_survives_the_fallback():
    guess = infer_quantity("delta SG-01", BAR, llm=answers({"quantity": "stress"}))
    assert guess.source == "llm" and guess.is_difference


def test_the_threshold_is_the_caller_s():
    # 0.6 is below the default 0.7, so the model is asked; raising the bar under it is not.
    quiet: list[str] = []
    infer_quantity("XA-7", BAR, llm=answers({"quantity": "stress"}, record=quiet), min_confidence=0.5)
    assert quiet == []


@pytest.mark.parametrize("name", ["TT-101 PV", "PT-204", "FT-12"])
def test_names_the_rules_already_read_are_left_alone(name):
    guess = infer_quantity(name, CELSIUS, llm=answers({"quantity": "pressure"}))
    assert guess.source == "rules"
    assert guess.quantity in QUANTITIES
