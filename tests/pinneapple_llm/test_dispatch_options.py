"""Exercise provider request options without sending requests to model services."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

from pinneapple_llm import call_llm


SCHEMA = {"type": "object", "properties": {"answer": {"type": "integer"}},
          "required": ["answer"], "additionalProperties": False}


def test_anthropic_json_mode_serializes_tool_input(monkeypatch):
    create = Mock(return_value=SimpleNamespace(content=[
        SimpleNamespace(type="tool_use", name="return_json", input={"answer": 2}),
    ]))
    anthropic = SimpleNamespace(Anthropic=Mock(return_value=SimpleNamespace(
        messages=SimpleNamespace(create=create)
    )))
    monkeypatch.setitem(sys.modules, "anthropic", anthropic)

    result = call_llm("One plus one", json_mode=True, max_tokens=2048, temperature=0)

    assert json.loads(result) == {"answer": 2}
    sent = create.call_args.kwargs
    assert sent["max_tokens"] == 2048
    assert sent["temperature"] == 0
    assert sent["tool_choice"] == {"type": "auto"}


def test_openai_receives_json_schema_and_options(monkeypatch):
    create = Mock(return_value=SimpleNamespace(choices=[
        SimpleNamespace(message=SimpleNamespace(content='{"answer": 2}')),
    ]))
    openai = SimpleNamespace(OpenAI=Mock(return_value=SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )))
    monkeypatch.setitem(sys.modules, "openai", openai)

    result = call_llm("One plus one", provider="openai", json_schema=SCHEMA,
                      max_tokens=512, temperature=0.2)

    assert json.loads(result) == {"answer": 2}
    sent = create.call_args.kwargs
    assert sent["max_tokens"] == 512
    assert sent["temperature"] == 0.2
    assert sent["response_format"]["json_schema"]["schema"] == SCHEMA


def test_ollama_receives_schema_and_settings(monkeypatch):
    response = Mock()
    response.json.return_value = {"message": {"content": '{"answer": 2}'}}
    post = Mock(return_value=response)
    monkeypatch.setattr("requests.post", post)

    result = call_llm("One plus one", provider="ollama", json_schema=SCHEMA,
                      max_tokens=512, temperature=0)

    assert json.loads(result) == {"answer": 2}
    payload = post.call_args.kwargs["json"]
    assert payload["format"] == SCHEMA
    assert payload["options"] == {"num_predict": 512, "temperature": 0}
