"""``ScenarioGenerator.from_prompt``: the keyword parser answers first, and a
model may only replace the cavity/air/Re=1000 default it falls back to when none
of its lists matched anything.

The model is ``LLMAssist(call=...)``, so no server is needed. What the proposal
had to clear is asserted where it matters: the refusals name the check that
refused them.
"""
from __future__ import annotations

import json

import pytest

from pinneapple_llm import assist as A
from pinneapple_llm.assist import LLMAssist
from pinneapple_worldmodel.scenario_generator import ScenarioGenerator

# No geometry keyword, no fluid word, no Reynolds number: every value the parser
# returns for it is one of its defaults.
UNMATCHED = "wash of a spinning impeller"
GOOD = {"domain": "fluid_dynamics", "geometry": "pipe", "fluid": "water",
        "Re": 5000.0, "regime": "turbulent"}


def canned(payload: dict | str) -> LLMAssist:
    """An ``LLMAssist`` whose model always answers with ``payload``."""
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return LLMAssist(call=lambda prompt, system: text)


@pytest.fixture
def proposals(monkeypatch):
    """Every :class:`Proposal` ``_propose_spec`` produced, kept for inspection."""
    seen = []
    real = A.propose_and_check

    def spy(*args, **kwargs):
        proposal = real(*args, **kwargs)
        seen.append(proposal)
        return proposal

    monkeypatch.setattr(A, "propose_and_check", spy)
    return seen


@pytest.fixture
def gen():
    return ScenarioGenerator()


# --------------------------------------------------------------------------- no model
def test_without_a_model_the_keyword_parse_is_the_whole_story(gen):
    spec = gen.from_prompt("turbulent pipe flow of water at Re=5000")
    assert spec.extra == {}                      # no provenance key, as before
    assert spec.name == "pipe_ns2d_5000" and spec.fluid["name"] == "water"
    assert spec.geometry == {"type": "pipe"}

    default = gen.from_prompt(UNMATCHED)         # every value a default, and it says so nowhere
    assert default.extra == {}
    assert default.name == "cavity_ns2d_1000" and default.fluid["name"] == "air"


def test_a_keyword_match_never_asks_the_model(gen):
    def boom(prompt, system):
        raise AssertionError("the model was asked about a prompt that already matched")

    spec = gen.from_prompt("turbulent pipe flow of water at Re=5000", llm=LLMAssist(call=boom))
    assert spec.name == "pipe_ns2d_5000" and spec.extra == {"source": "keywords"}


# --------------------------------------------------------------------------- accepted
def test_a_checked_proposal_replaces_the_default(gen):
    spec = gen.from_prompt(UNMATCHED, llm=canned({**GOOD, "sensors": ["rgb", "thermal"]}))
    assert spec.extra == {"source": "llm"}
    assert spec.name == "pipe_ns2d_5000" and spec.domain == "fluid_dynamics"
    assert spec.fluid["name"] == "water"
    assert spec.sensor_config["sensors"] == ["rgb", "thermal"]
    assert spec.sensor_config["fov"] == 60.0     # the rest of the default config kept


# --------------------------------------------------------------------------- refused
def test_a_reynolds_number_that_is_not_positive_is_refused(gen, proposals):
    for re_ in (0.0, -5.0):
        spec = gen.from_prompt(UNMATCHED, llm=canned({**GOOD, "Re": re_}))
        assert spec.extra == {"source": "default"} and spec.name == "cavity_ns2d_1000"
        assert "is not a positive, finite Reynolds number" in proposals[-1].problems[0]


def test_a_regime_that_disagrees_with_its_own_reynolds_number_is_refused(gen, proposals):
    # Re=100 in a pipe is laminar; the model says turbulent
    spec = gen.from_prompt(UNMATCHED, llm=canned({**GOOD, "Re": 100.0}))
    assert spec.extra == {"source": "default"}
    assert "was stated, but Re=100 in a pipe is 'laminar'" in proposals[0].problems[0]


def test_the_same_words_are_accepted_for_a_number_that_does_match(gen):
    spec = gen.from_prompt(UNMATCHED, llm=canned({**GOOD, "Re": 100.0, "regime": "laminar"}))
    assert spec.extra == {"source": "llm"} and spec.name == "pipe_ns2d_100"


@pytest.mark.parametrize("bad", [
    {"fluid": "mercury"},          # not in the fluid database
    {"geometry": "turbine"},       # not a geometry _dict_to_spec knows
    {"domain": "astrology"},       # not one of the documented domains
    {"regime": "chaotic"},         # not a regime classify_flow_regime can return
])
def test_values_outside_the_enums_are_refused_rather_than_defaulted(gen, bad):
    spec = gen.from_prompt(UNMATCHED, llm=canned({**GOOD, **bad}))
    assert spec.extra == {"source": "default"} and spec.name == "cavity_ns2d_1000"


def test_the_guardrail_has_the_last_word(gen, monkeypatch):
    from pinneapple_llm import guardrail

    monkeypatch.setattr(guardrail.PhysicsGuardrail, "check_parameters", lambda self: guardrail.CheckResult(
        name="dimensional_analysis", passed=False, detail="Re must be > 0"))
    spec = gen.from_prompt(UNMATCHED, llm=canned(GOOD))
    assert spec.extra == {"source": "default"}


def test_an_out_of_schema_key_is_dropped(gen, proposals):
    spec = gen.from_prompt(UNMATCHED, llm=canned({**GOOD, "solver": "neural", "n_steps": 8}))
    assert spec.extra == {"source": "llm"} and spec.scenario.solver == "builtin"
    assert [d["reason"] for d in proposals[0].dropped] == ["not a field of this proposal"] * 2


def test_an_answer_that_is_not_json_keeps_the_default(gen, proposals):
    spec = gen.from_prompt(UNMATCHED, llm=canned("Probably a pipe with water in it."))
    assert spec.extra == {"source": "default"} and spec.name == "cavity_ns2d_1000"
    assert proposals[0].problems[0].startswith("the model did not return")
