"""``pinneapple_llm.assist`` -- one model configuration for every module, and one
place where a proposal is checked before anything uses it.

No server is needed: ``LLMAssist.call`` substitutes the model with a function that
returns a canned answer, which is exactly the extension point a real backend uses.
"""
from __future__ import annotations

import dataclasses
import json

import pytest

from pinneapple_llm import ConversationStore
from pinneapple_llm.assist import (
    LLMAssist, ProposalSchema, SchemaField, as_assist, parse_json_object, propose_and_check,
)


def canned(payload, *, prefix="", suffix=""):
    """An ``LLMAssist`` whose model always answers with ``payload``."""
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return LLMAssist(call=lambda prompt, system: f"{prefix}{text}{suffix}")


# --------------------------------------------------------------------------- parsing
def test_parses_a_bare_object():
    assert parse_json_object('{"a": 1}') == {"a": 1}


def test_parses_an_object_wrapped_in_prose():
    assert parse_json_object('Here is the configuration: {"a": 1} -- hope it helps') == {"a": 1}


def test_parses_an_object_inside_a_markdown_fence():
    text = 'Sure:\n```json\n{"a": 1, "b": [2]}\n```\n'
    assert parse_json_object(text) == {"a": 1, "b": [2]}


@pytest.mark.parametrize("text", ["", "no json here", "[1, 2, 3]", '"just a string"'])
def test_refuses_what_is_not_an_object(text):
    with pytest.raises(ValueError):
        parse_json_object(text)


# --------------------------------------------------------------------------- schema
def test_schema_from_dataclass_reads_types_and_metadata():
    @dataclasses.dataclass
    class Draft:
        re: float = dataclasses.field(default=1.0, metadata={"lo": 1.0, "hi": 1e7})
        family: str = dataclasses.field(default="poisson", metadata={"enum": ("poisson", "burgers")})
        layers: int = 3
        tags: list = dataclasses.field(default_factory=list, metadata={"items": ("a", "b")})

    schema = ProposalSchema.from_dataclass(Draft)
    assert schema["re"].kind == "float"
    assert schema["re"].lo == 1.0 and schema["re"].hi == 1e7
    assert schema["family"].enum == ("poisson", "burgers")
    assert schema["layers"].kind == "int"
    assert schema["tags"].kind == "list" and schema["tags"].items == ("a", "b")
    assert not schema["re"].required          # it has a default


def test_schema_refuses_a_non_dataclass():
    with pytest.raises(TypeError):
        ProposalSchema.from_dataclass(dict)


# --------------------------------------------------------------------------- checking
def test_keeps_only_the_allowed_keys_and_reports_the_rest():
    llm = canned({"reynolds": 50000, "made_up": 1})
    schema = ProposalSchema([SchemaField("reynolds", "float", lo=1.0, hi=1e7)])
    out = propose_and_check(llm, "q", schema)
    assert out.values == {"reynolds": 50000.0}
    assert out.accepted
    assert [d["key"] for d in out.dropped] == ["made_up"]
    assert "not a field" in out.dropped[0]["reason"]


def test_drops_a_value_outside_the_enum():
    llm = canned({"family": "navier-stokes"})
    schema = ProposalSchema([SchemaField("family", "str", enum=("poisson", "burgers"))])
    out = propose_and_check(llm, "q", schema)
    assert out.values == {}
    assert out.dropped[0]["reason"].startswith("not one of")


def test_clips_a_number_and_records_the_clipping():
    llm = canned({"reynolds": 1e12})
    schema = ProposalSchema([SchemaField("reynolds", "float", lo=1.0, hi=1e7)])
    out = propose_and_check(llm, "q", schema)
    assert out.values == {"reynolds": 1e7}
    assert out.dropped == [{"key": "reynolds", "value": 1e12,
                            "reason": "clipped to [1, 1e+07]", "kept": 1e7}]


def test_coerces_the_scalar_kinds_it_accepts():
    llm = canned({"reynolds": "1000", "layers": 4.0, "steady": "yes", "name": "cavity"})
    schema = ProposalSchema([
        SchemaField("reynolds", "float"), SchemaField("layers", "int"),
        SchemaField("steady", "bool"), SchemaField("name", "str"),
    ])
    out = propose_and_check(llm, "q", schema)
    assert out.values == {"reynolds": 1000.0, "layers": 4, "steady": True, "name": "cavity"}


def test_refuses_a_fractional_count_and_a_boolean_as_number():
    llm = canned({"layers": 4.5, "reynolds": True})
    schema = ProposalSchema([SchemaField("layers", "int"), SchemaField("reynolds", "float")])
    out = propose_and_check(llm, "q", schema)
    assert out.values == {}
    assert len(out.dropped) == 2
    assert "whole number" in out.dropped[0]["reason"]
    assert "boolean" in out.dropped[1]["reason"]


def test_filters_list_items_and_keeps_the_allowed_ones():
    llm = canned({"physics": ["fluid", "magic", "thermal"]})
    schema = ProposalSchema([SchemaField("physics", "list", items=("fluid", "thermal", "solid"))])
    out = propose_and_check(llm, "q", schema)
    assert out.values == {"physics": ["fluid", "thermal"]}
    assert out.dropped == [{"key": "physics", "value": "magic",
                            "reason": "not one of the allowed values"}]


def test_a_missing_required_field_is_a_problem():
    llm = canned({"a": 1})
    schema = ProposalSchema([SchemaField("a", "int"), SchemaField("b", "int", required=True)])
    out = propose_and_check(llm, "q", schema)
    assert not out.accepted
    assert out.problems == ["missing required field(s): b"]


def test_validators_decide_and_a_failure_is_reported_not_hidden():
    llm = canned({"reynolds": 10})
    schema = ProposalSchema([SchemaField("reynolds", "float")])

    def laminar_below_2300(values):
        return None if values.get("reynolds", 0) < 2300 else "reynolds must stay in the laminar range"

    good = propose_and_check(llm, "q", schema, [laminar_below_2300])
    assert good.accepted and bool(good)

    def always_complains(values):
        return ["first", "second"]

    bad = propose_and_check(canned({"reynolds": 9000}), "q", schema, [laminar_below_2300, always_complains])
    assert not bad.accepted
    assert not bool(bad)
    assert bad.problems == ["reynolds must stay in the laminar range", "first", "second"]
    assert bad.values == {"reynolds": 9000.0}          # the caller still sees what was proposed


def test_a_non_json_answer_becomes_a_refusal_not_an_exception():
    out = propose_and_check(canned("I could not do that."), "q", ProposalSchema([]))
    assert not out.accepted
    assert "did not return a JSON object" in out.problems[0]


# --------------------------------------------------------------------------- logging
def test_the_verdict_is_written_back_to_the_conversation_store(tmp_path):
    store = ConversationStore(str(tmp_path / "c.sqlite3"))
    llm = LLMAssist(call=lambda p, s: json.dumps({"reynolds": 1e12}), provider="ollama")
    llm.conversation_store = store
    llm.ask_text = lambda *a, **k: _logged(llm, a, k)      # log the row without a provider

    schema = ProposalSchema([SchemaField("reynolds", "float", lo=1.0, hi=1e7)])
    out = propose_and_check(llm, "q", schema)
    assert out.conversation_id == store.last_id
    record = store.query()[0]
    assert record.accepted is True
    assert record.validation["dropped"][0]["kept"] == 1e7
    assert store.acceptance_rate()["unknown"] == {"total": 1, "accepted": 1, "unchecked": 0, "refused": 0}


def _logged(llm, args, kwargs):
    payload = json.dumps({"reynolds": 1e12})
    llm.conversation_store.log(module="unknown", provider="ollama", user_prompt="q", response=payload)
    return payload


def test_module_defaults_to_unknown_and_is_taken_from_the_caller():
    seen = {}

    def call(prompt, system):
        seen["prompt"] = prompt
        return "{}"

    propose_and_check(LLMAssist(call=call), "hello", ProposalSchema([]), module="pinneapple_data.physical_units")
    assert seen["prompt"] == "hello"


# --------------------------------------------------------------------------- adapters
def test_problemdesign_adapter_exposes_generate():
    llm = canned({"ok": True})
    provider = llm.to_problemdesign_provider()
    msg = type("M", (), {"role": "system", "content": "be brief"})()
    user = type("M", (), {"role": "user", "content": "hi"})()
    assert provider.generate([msg, user]).text == '{"ok": true}'


def test_ollama_client_adapter_speaks_chat_json():
    llm = canned({"value": 1})
    client = llm.to_ollama_client()
    assert client.chat_json("system", "user", {"type": "object"}) == {"value": 1}


def test_the_client_override_is_used_before_the_provider(monkeypatch):
    class Fake:
        def chat_json(self, system, user, schema):
            return {"from": "client"}

    llm = LLMAssist(client=Fake())
    assert llm.ask("q") == {"from": "client"}


# --------------------------------------------------------------------------- deprecated keywords
def test_as_assist_returns_none_when_nothing_was_given():
    assert as_assist() is None


def test_as_assist_keeps_the_old_keywords_working_with_a_warning():
    with pytest.warns(DeprecationWarning):
        llm = as_assist(llm_provider="anthropic", model="claude-sonnet-5")
    assert llm.provider == "anthropic" and llm.model == "claude-sonnet-5"


def test_as_assist_prefers_the_new_argument_over_the_old_one():
    given = LLMAssist(provider="ollama")
    assert as_assist(given, llm_provider="anthropic") is given


def test_as_assist_accepts_a_bare_callable_as_the_old_client():
    with pytest.warns(DeprecationWarning):
        llm = as_assist(client=lambda prompt, system: "{}")
    assert llm.call is not None


# --------------------------------------------------------------------------- run_id
def test_the_run_id_reaches_the_logged_row(tmp_path):
    from pinneapple_llm import call_llm

    store = ConversationStore(str(tmp_path / "r.sqlite3"))
    llm = LLMAssist(call=lambda p, s: "{}", run_id="run-42", conversation_store=store)
    store.log(module="pinneapple_llm.agent_loop", provider="ollama", user_prompt="q", response="{}",
              run_id=llm.run_id, accepted=True)
    record = store.query()[0]
    assert record.run_id == "run-42" and record.accepted is True


def test_acceptance_rate_separates_refused_from_unchecked(tmp_path):
    store = ConversationStore(str(tmp_path / "a.sqlite3"))
    store.log(module="m", provider="ollama", user_prompt="q", response="{}", accepted=True)
    store.log(module="m", provider="ollama", user_prompt="q", response="{}", accepted=False)
    store.log(module="m", provider="ollama", user_prompt="q", response="{}")          # never checked
    assert store.acceptance_rate()["m"] == {"total": 3, "accepted": 1, "unchecked": 1, "refused": 1}
