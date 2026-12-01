"""#550 -- ``hpo_experiments`` and ``formfill`` on the shared provider layer.

Both packages grew a provider of their own. They keep their defaults (Gemini for
the research agents, the standard-library Ollama client for form filling) and now
also accept a ``pinneapple_llm.LLMAssist``, so a local model or any other
configured provider runs the same code. formfill's quote check is untouched: it
is what separates a value read from the document from a value invented.

No server is needed anywhere here: ``LLMAssist.call`` stands in for the model.
"""
from __future__ import annotations

import json

import pytest

import pinneapple_data.formfill as ff
from pinneapple_llm import LLMAssist
from pinneapple_tools.hpo_experiments.providers import as_provider


def answers(payload):
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return LLMAssist(call=lambda prompt, system: text)


# --------------------------------------------------------------------------- hpo
class _Gemini:
    def generate(self, **_):
        return "from gemini"


def test_the_gemini_provider_passes_through_untouched():
    given = _Gemini()
    assert as_provider(given) is given


def test_an_assist_is_adapted_to_the_generate_shape():
    provider = as_provider(answers({"ok": True}))
    assert provider.generate(prompt="read this", schema={"type": "object"}) == '{"ok": true}'


def test_the_adapter_passes_the_budget_and_the_schema_through():
    seen = {}

    class Recording(LLMAssist):
        def ask_text(self, prompt, system="", module="unknown", **kw):
            seen.update(kw, prompt=prompt, system=system)
            return "{}"

    as_provider(Recording()).generate(prompt="p", system="s", schema={"type": "object"},
                                      temperature=0.1, max_tokens=99)
    assert seen["temperature"] == 0.1 and seen["max_tokens"] == 99
    assert seen["json_mode"] is True and seen["json_schema"] == {"type": "object"}
    assert seen["prompt"] == "p" and seen["system"] == "s"


def test_something_that_speaks_neither_shape_is_refused():
    with pytest.raises(TypeError):
        as_provider(object())


def test_the_research_agents_accept_an_assist():
    from pinneapple_tools.hpo_experiments.agents.extractor import ExtractorAgent

    agent = ExtractorAgent(answers({"items": []}))
    assert hasattr(agent.provider, "generate")


# --------------------------------------------------------------------------- formfill
def _pump_doc():
    return ff.Document("pump.pdf", ["Item number: P-101A\nService: crude oil"])


def _pump_answer(**over):
    return {"answers": [{"key": "tag", "value": "P-101A", "quote": "Item number: P-101A", "page": 1, **over}]}


def test_formfill_accepts_an_assist_as_the_client():
    spec = ff.get_spec("pump")
    accepted, rejected = ff.extract_with_llm(_pump_doc(), spec, client=answers(_pump_answer()))
    assert [c.value for c in accepted] == ["P-101A"]
    assert rejected == []


def test_the_quote_check_still_refuses_a_value_the_document_does_not_have():
    spec = ff.get_spec("pump")
    fabricated = {"answers": [{"key": "tag", "value": "P-999", "quote": "Item number: P-999", "page": 1}]}
    accepted, rejected = ff.extract_with_llm(_pump_doc(), spec, client=answers(fabricated))
    assert accepted == []
    assert rejected[0]["reason"] == "quote not found in the document text"


def test_the_value_must_be_inside_the_quote_it_cites():
    spec = ff.get_spec("pump")
    moved = {"answers": [{"key": "tag", "value": "P-202B", "quote": "Item number: P-101A", "page": 1}]}
    accepted, rejected = ff.extract_with_llm(_pump_doc(), spec, client=answers(moved))
    assert accepted == []
    assert rejected[0]["reason"] == "value is not in the quoted text"


def test_the_default_client_is_still_the_standard_library_one():
    assert isinstance(ff.llm._as_client(None), ff.OllamaClient)


def test_an_object_without_chat_json_is_refused_with_a_clear_message():
    with pytest.raises(TypeError, match="chat_json"):
        ff.extract_with_llm(_pump_doc(), ff.get_spec("pump"), client=object())
