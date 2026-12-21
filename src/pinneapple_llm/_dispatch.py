"""Provider-agnostic LLM call dispatch, shared by ``draft.py``,
``geometry_draft.py``, ``research.py`` and ``twin_draft.py`` -- one place
that knows how to reach Anthropic, OpenAI, or a local Ollama server, and
one place that logs every call to a :class:`ConversationStore` when one is
configured (see that module's docstring for why: auditability of what was
actually asked/answered, and the dataset :mod:`finetune` trains on).

Logging is opt-in per call (pass ``conversation_store=``) rather than a
hidden global default, so "every LLM call in this process gets written to
disk" is something a caller chooses, not something that happens to them.
"""
from __future__ import annotations

import json
from typing import Any

from ._hosted import HOSTED, options, resolve

_PROVIDERS = ("anthropic", "openai", "openai_compatible", "ollama", *HOSTED)


def call_llm(
    prompt: str,
    *,
    provider: str = "anthropic",
    model: str | None = None,
    api_key: str | None = None,
    system: str = "",
    json_mode: bool = False,
    json_schema: dict[str, Any] | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    module: str = "unknown",
    run_id: str | None = None,
    conversation_store=None,
    **provider_kwargs,
) -> str:
    """Dispatch a single prompt to whichever provider is requested and
    return the raw text response. See individual provider modules for
    what ``**provider_kwargs`` accepts (``host``/``port``/``timeout`` for
    ``"ollama"``; ``base_url`` for ``"openai"`` / ``"openai_compatible"`` (any server speaking the OpenAI
    chat API: vLLM, LM Studio, llama.cpp, a user-hosted model) and for ``"anthropic"`` (any endpoint speaking the
    Anthropic Messages API, such as a gateway; ``ANTHROPIC_BASE_URL`` is honoured by the SDK when none is given).
    Set ``json_mode`` for a JSON object. Pass ``json_schema`` for structured output
    with Ollama or an OpenAI-compatible model. Token and temperature overrides
    are optional.
    """
    base_url = provider_kwargs.pop("base_url", None)
    generation_options: dict[str, Any] = {}
    if temperature is not None:
        generation_options["temperature"] = temperature
    if provider == "anthropic":
        if json_schema is not None:
            raise ValueError("json_schema is supported by Ollama and OpenAI-compatible models.")
        import anthropic

        # base_url reaches any endpoint that speaks the Anthropic Messages API -- a gateway in front of Claude
        # (``https://api.infinitemodel.app``), a proxy, or a self-hosted compatible server. Without it the SDK's
        # own default (and the ANTHROPIC_BASE_URL environment variable) applies, unchanged.
        kwargs = {"base_url": base_url} if base_url else {}
        client = anthropic.Anthropic(api_key=api_key, **kwargs)
        system_prompt = system or "You are a helpful assistant."
        if json_mode:
            generation_options["tools"] = [{
                "name": "return_json",
                "description": "Return the final answer as a JSON object.",
                "input_schema": {"type": "object", "additionalProperties": True},
            }]
            generation_options["tool_choice"] = {"type": "auto"}
            system_prompt += "\nReturn the answer using the return_json tool. If you reply in text, output only a JSON object."
        msg = client.messages.create(
            model=model or "claude-sonnet-5",
            max_tokens=int(max_tokens) if max_tokens is not None else 1024,
            system=system_prompt,
            messages=[{"role": "user", "content": prompt}],
            **generation_options,
        )
        response = "".join(block.text for block in msg.content if hasattr(block, "text"))
        if json_mode:
            # a long object can come back as more than one call to the returning tool -- the merge is lossless when
            # the pieces carry different keys, which is what a model splitting "parameters" from "components" gives
            pieces = [block.input for block in msg.content
                      if getattr(block, "type", None) == "tool_use" and block.name == "return_json"
                      and isinstance(block.input, dict)]
            merged: dict[str, Any] = {}
            for piece in pieces:
                merged.update(piece)
            try:
                result = merged if merged else json.loads(response)
            except ValueError as exc:
                raise ValueError("Anthropic did not return a valid JSON object.") from exc
            if not isinstance(result, dict):
                raise ValueError("Anthropic did not return a valid JSON object.")
            response = json.dumps(result)

    elif provider in ("openai", "openai_compatible", *HOSTED):
        if provider in HOSTED:
            model, api_key, base_url = resolve(provider, model, api_key, base_url)
            if options(provider):
                generation_options["extra_body"] = options(provider)
            if provider == "kimi":
                generation_options.pop("temperature", None)
            if json_mode:
                system = (system or "") + "\nReturn only a valid JSON object."
        if provider == "openai_compatible" and not base_url:
            raise ValueError("provider 'openai_compatible' needs base_url (e.g. http://localhost:8000/v1)")
        import openai

        client = openai.OpenAI(api_key=api_key or ("not-needed" if base_url else None), base_url=base_url)
        if json_schema is not None:
            generation_options["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": json_schema},
            }
        elif json_mode:
            generation_options["response_format"] = {"type": "json_object"}
        if max_tokens is not None:
            generation_options["max_completion_tokens" if provider == "kimi" else "max_tokens"] = int(max_tokens)
        resp = client.chat.completions.create(
            model=model or "gpt-4o",
            messages=[
                {"role": "system", "content": system or "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ],
            **generation_options,
        )
        response = resp.choices[0].message.content

    elif provider == "ollama":
        from .local_llm import call_ollama

        response = call_ollama(
            prompt, model or "llama3.1", api_key, system,
            json_mode=json_mode, json_schema=json_schema, max_tokens=max_tokens,
            temperature=temperature, **provider_kwargs,
        )

    else:
        raise ValueError(f"unknown provider '{provider}', expected one of {_PROVIDERS}")

    if conversation_store is not None:
        conversation_store.log(
            module=module, provider=provider, model=model,
            system_prompt=system or None, user_prompt=prompt, response=response,
            run_id=run_id,
        )

    return response
