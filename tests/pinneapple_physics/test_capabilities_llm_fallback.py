"""``identify_pde`` / ``suggest_problem_spec``: the keyword scorer stays the first
answer, and only the "custom" answer it gives when nothing scored at all may be
replaced by a model -- and only by a family this registry already knows.

The model is ``LLMAssist(call=...)``, so no server is needed. Where the refusal
*reason* is what matters, the proposals are spied on: ``_propose_family`` imports
``propose_and_check`` at call time, so replacing it in its own module is enough.
"""
from __future__ import annotations

import json

import pytest

from pinneapple_llm import assist as A
from pinneapple_llm.assist import LLMAssist
from pinneapple_physics.pde_environment import capabilities as C

# No alias, tag or description word of any registered family appears in this.
UNMATCHED = "a spinning impeller wash"


def canned(payload: dict | str) -> LLMAssist:
    """An ``LLMAssist`` whose model always answers with ``payload``."""
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return LLMAssist(call=lambda prompt, system: text)


@pytest.fixture
def proposals(monkeypatch):
    """Every :class:`Proposal` ``_propose_family`` produced, kept for inspection."""
    seen = []
    real = A.propose_and_check

    def spy(*args, **kwargs):
        proposal = real(*args, **kwargs)
        seen.append(proposal)
        return proposal

    monkeypatch.setattr(A, "propose_and_check", spy)
    return seen


# --------------------------------------------------------------------------- no model
def test_without_a_model_the_keyword_answers_are_the_ones_that_shipped():
    assert C.identify_pde("heat equation in a rod") == [("heat_equation", 5.0), ("poisson", 1.0)]
    assert C.identify_pde(UNMATCHED) == []
    assert C.suggest_problem_spec("viscous burgers shock") == {
        "kind": "burgers", "fields": ["u"], "coords": ["x", "t"],
        "default_params": {"nu": 0.01}, "tags": ["cfd", "nonlinear"], "confidence": 5.0,
    }
    assert C.suggest_problem_spec("qwxz") == {
        "kind": "custom", "fields": ["u"], "coords": ["x", "t"],
        "default_params": {}, "tags": [], "confidence": 0.0,
    }


def test_a_keyword_match_never_asks_the_model():
    def boom(prompt, system):
        raise AssertionError("the model was asked about a description that already scored")

    C.identify_pde("heat equation in a rod", llm=LLMAssist(call=boom))
    out = C.suggest_problem_spec("viscous burgers shock", llm=LLMAssist(call=boom))
    assert out["kind"] == "burgers" and out["source"] == "keywords"


# --------------------------------------------------------------------------- accepted
def test_a_family_the_registry_knows_is_taken_from_the_model():
    llm = canned({"kind": "navier_stokes", "confidence": 0.7,
                  "fields": ["u", "v", "p"], "coords": ["x", "y", "t"]})
    assert C.identify_pde(UNMATCHED, llm=llm) == [("navier_stokes", 0.7)]

    out = C.suggest_problem_spec(UNMATCHED, llm=llm)
    assert out == {
        "kind": "navier_stokes", "fields": ["u", "v", "p"], "coords": ["x", "y", "t"],
        # the registry's coefficients, never a number the model invented
        "default_params": {"Re": 100.0, "rho": 1.0, "mu": 0.01},
        "tags": ["cfd", "fluid"], "confidence": 0.7, "source": "llm",
    }


def test_the_family_hints_stand_in_when_the_model_names_none():
    llm = canned({"kind": "darcy", "confidence": 0.4})
    out = C.suggest_problem_spec(UNMATCHED, llm=llm)
    assert out["fields"] == ["p"] and out["coords"] == ["x", "y"] and out["source"] == "llm"


# --------------------------------------------------------------------------- refused
def test_a_family_the_registry_does_not_know_is_refused(proposals):
    llm = canned({"kind": "magnetohydrodynamics", "confidence": 0.9})
    assert C.identify_pde(UNMATCHED, llm=llm) == []
    assert C.suggest_problem_spec(UNMATCHED, llm=llm)["source"] == "default"
    assert "not a family this registry knows" in proposals[0].problems[0]


def test_fields_and_coords_the_family_does_not_declare_are_refused(proposals):
    # "poisson" is a real family, but "T" is not one of its fields
    llm = canned({"kind": "poisson", "confidence": 0.8, "fields": ["T"], "coords": ["x", "y"]})
    assert C.suggest_problem_spec(UNMATCHED, llm=llm)["kind"] == "custom"
    assert "fields ['T'] are not poisson's own" in proposals[0].problems[0]


def test_a_confidence_outside_the_unit_interval_is_clipped_not_refused(proposals):
    llm = canned({"kind": "poisson", "confidence": 2.5})
    assert C.suggest_problem_spec(UNMATCHED, llm=llm)["confidence"] == 1.0
    assert proposals[0].dropped[0]["key"] == "confidence" and proposals[0].dropped[0]["kept"] == 1.0


def test_a_proposal_without_a_confidence_is_refused(proposals):
    llm = canned({"kind": "poisson"})
    assert C.suggest_problem_spec(UNMATCHED, llm=llm)["source"] == "default"
    assert "missing required field(s): confidence" in proposals[0].problems


def test_an_out_of_schema_key_is_dropped(proposals):
    llm = canned({"kind": "poisson", "confidence": 0.6, "parameters": {"f": 3.0}})
    out = C.suggest_problem_spec(UNMATCHED, llm=llm)
    assert out["source"] == "llm" and "parameters" not in out
    assert proposals[0].dropped == [
        {"key": "parameters", "value": {"f": 3.0}, "reason": "not a field of this proposal"},
    ]


def test_an_answer_that_is_not_json_keeps_the_fallback(proposals):
    assert C.suggest_problem_spec(UNMATCHED, llm=canned("I am fairly sure it is Poisson."))["kind"] == "custom"
    assert proposals[0].problems[0].startswith("the model did not return")
