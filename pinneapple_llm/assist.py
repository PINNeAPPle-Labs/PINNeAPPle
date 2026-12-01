"""One language-model configuration for every module, and one place where a
model proposal is checked before anything uses it.

Two pieces live here:

``LLMAssist``
    the configuration -- provider, model, key, conversation store, and a
    ``call`` override for tests -- plus the adapters that let the packages
    which grew their own providers (``pinneapple_problemdesign``,
    ``pinneapple_tools.hpo_experiments``, ``pinneapple_data.formfill``) drop
    them and use this one instead.

``propose_and_check``
    the pattern every caller should use: the model answers in JSON, and this
    function keeps only the allowed keys and enum values, clips numbers to
    their range, and runs the caller's validators. What comes back is a
    :class:`Proposal` whose ``values`` the caller may use and whose
    ``dropped`` list says exactly what was refused and why, so a rejected
    answer is reported rather than silently repaired.

The rule is the one ``PhysicsGuardrail`` applies to results, applied to
inputs: the model proposes, PINNeAPPle checks.
"""
from __future__ import annotations

import json
import re
import warnings
from collections.abc import Callable, Iterable, Sequence
from dataclasses import MISSING, dataclass, field, fields, is_dataclass
from typing import Any

__all__ = [
    "LLMAssist",
    "as_assist",
    "Proposal",
    "ProposalSchema",
    "SchemaField",
    "propose_and_check",
    "parse_json_object",
]


# --------------------------------------------------------------------------- config
@dataclass
class LLMAssist:
    """Which model to ask, and where to log the exchange.

    ``provider``: ``"ollama"`` (local, no key), ``"anthropic"``, ``"openai"`` or
    ``"openai_compatible"`` (any server speaking the OpenAI chat API: vLLM,
    LM Studio, llama.cpp). ``call`` overrides the whole dispatch -- a function
    ``(prompt, system) -> str`` returning JSON, which is how tests and custom
    backends plug in. ``client`` likewise overrides it, for an object already
    speaking ``chat_json(system, user, schema)`` (for example
    :class:`pinneapple_data.formfill.llm.OllamaClient`).
    """

    provider: str = "ollama"
    model: str | None = None
    api_key: str | None = None
    conversation_store: Any = None
    call: Callable[[str, str], str] | None = None
    provider_kwargs: dict[str, Any] | None = None
    client: Any = None
    run_id: str | None = None

    # -- raw access ---------------------------------------------------------
    def ask_text(
        self,
        prompt: str,
        system: str = "",
        module: str = "unknown",
        *,
        json_mode: bool = False,
        json_schema: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        """Dispatch one prompt and return the raw text."""
        if self.call is not None:
            return self.call(prompt, system)
        if self.client is not None:
            chat = getattr(self.client, "chat_json", None)
            if chat is None:
                raise TypeError("client= must provide chat_json(system, user, schema)")
            return json.dumps(chat(system, prompt, json_schema or {"type": "object"}))
        from ._dispatch import call_llm

        return call_llm(
            prompt,
            provider=self.provider,
            model=self.model,
            api_key=self.api_key,
            system=system,
            json_mode=json_mode,
            json_schema=json_schema,
            max_tokens=max_tokens,
            temperature=temperature,
            module=module,
            run_id=self.run_id,
            conversation_store=self.conversation_store,
            **(self.provider_kwargs or {}),
        )

    def ask(
        self,
        prompt: str,
        system: str = "",
        module: str = "unknown",
        *,
        json_schema: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        """Dispatch one prompt and return it parsed as a JSON object."""
        raw = self.ask_text(prompt, system, module, json_mode=True, json_schema=json_schema,
                            max_tokens=max_tokens, temperature=temperature)
        return parse_json_object(raw)

    # -- adapters to the packages that had their own ------------------------
    def to_problemdesign_provider(self) -> Any:
        """An object satisfying ``pinneapple_problemdesign.protocol.LLMProvider``."""
        assist = self

        class _AssistProvider:
            def generate(self, messages, *, temperature: float = 0.2, max_tokens: int = 800,
                         json_mode: bool = False) -> Any:
                system = "\n\n".join(m.content for m in messages if m.role == "system")
                user = "\n\n".join(m.content for m in messages if m.role != "system")
                text = assist.ask_text(user, system, "problemdesign", json_mode=json_mode,
                                       max_tokens=max_tokens, temperature=temperature)
                return _response(text)

        return _AssistProvider()

    def to_ollama_client(self) -> Any:
        """An object with ``chat_json(system, user, schema) -> dict``, the shape
        :func:`pinneapple_data.formfill.llm.extract_with_llm` expects, backed by
        whatever provider this assist is configured for (not only Ollama)."""
        return _ChatJSONClient(self)

    def to_hpo_provider(self) -> Any:
        """An object with the ``generate(prompt=, system=, schema=, ...) -> str`` shape
        the ``pinneapple_tools.hpo_experiments`` agents call, backed by this assist."""
        return _GenerateProvider(self)


def _response(text: str) -> Any:
    """``LLMResponse`` from problemdesign when importable, a stand-in otherwise."""
    try:
        from pinneapple_problemdesign.protocol import LLMResponse

        return LLMResponse(text=text, raw={"_provider": "pinneapple_llm"})
    except Exception:  # pragma: no cover - problemdesign is a sibling package
        return type("LLMResponse", (), {"text": text, "raw": {"_provider": "pinneapple_llm"}})()


class _ChatJSONClient:
    """``chat_json``-shaped view of an :class:`LLMAssist`."""

    def __init__(self, assist: LLMAssist):
        self.assist = assist

    def chat_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        return self.assist.ask(user, system, "formfill", json_schema=schema)


class _GenerateProvider:
    """``generate``-shaped view of an :class:`LLMAssist`, for the HPO research agents."""

    def __init__(self, assist: LLMAssist, module: str = "pinneapple_tools.hpo_experiments"):
        self.assist = assist
        self.module = module

    def generate(self, *, prompt: str, system: str | None = None, schema: Any = None,
                 temperature: float = 0.2, max_tokens: int = 4096, extra: dict[str, Any] | None = None) -> str:
        return self.assist.ask_text(
            prompt, system or "", self.module, json_mode=schema is not None,
            json_schema=schema if isinstance(schema, dict) else None,
            max_tokens=max_tokens, temperature=temperature,
        )


def as_assist(
    llm: LLMAssist | None = None,
    *,
    provider: str | None = None,
    llm_provider: str | None = None,
    llm_call: Callable[[str, str], str] | None = None,
    client: Any = None,
    model: str | None = None,
    api_key: str | None = None,
    conversation_store: Any = None,
    provider_kwargs: dict[str, Any] | None = None,
) -> LLMAssist | None:
    """Resolve an :class:`LLMAssist` from the new argument or the deprecated ones.

    Every module takes ``llm: LLMAssist | None = None`` and passes the rest
    through here, so the old keywords (``provider=``, ``llm_provider=``,
    ``llm_call=``, ``client=``) keep working and warn instead of breaking.
    Returns ``None`` when nothing was given, which means "no model, keep the
    existing behaviour".
    """
    if llm is not None:
        return llm
    legacy = {"provider": provider, "llm_provider": llm_provider, "llm_call": llm_call, "client": client}
    if not any(v is not None for v in legacy.values()):
        return None
    replaced = [k for k, v in legacy.items() if v is not None]
    warnings.warn(
        f"{', '.join(k + '=' for k in replaced)} on a pinneapple function is deprecated; "
        "pass llm=pinneapple_llm.LLMAssist(...) instead.",
        DeprecationWarning,
        stacklevel=3,
    )
    call = llm_call
    if call is None and callable(client) and not hasattr(client, "chat_json"):
        call = client
    return LLMAssist(
        provider=provider or llm_provider or "ollama",
        model=model,
        api_key=api_key,
        conversation_store=conversation_store,
        call=call,
        provider_kwargs=provider_kwargs,
        client=None if call is not None or callable(client) else client,
    )


# --------------------------------------------------------------------------- schema
_TRUE = {"true", "yes", "y", "1", "sim"}
_FALSE = {"false", "no", "n", "0", "nao", "não"}


@dataclass(frozen=True)
class SchemaField:
    """One key a proposal may carry, and the only values it may take.

    ``enum`` restricts scalars; ``items`` restricts the entries of a list;
    ``lo``/``hi`` clip a number and report the clipping. ``metadata`` on a
    dataclass field can supply the same three (``{"enum": ..., "lo": ...,
    "items": ...}``) when the schema comes from :meth:`ProposalSchema.from_dataclass`.
    """

    name: str
    kind: str = "str"
    enum: tuple[Any, ...] | None = None
    lo: float | None = None
    hi: float | None = None
    items: tuple[Any, ...] | None = None
    required: bool = False


@dataclass
class ProposalSchema:
    """The allowed shape of one proposal."""

    fields: dict[str, SchemaField] = field(default_factory=dict)

    def __init__(self, fields: Sequence[SchemaField] | dict[str, SchemaField] | None = None):
        if isinstance(fields, dict):
            self.fields = dict(fields)
        else:
            self.fields = {f.name: f for f in (fields or ())}

    def __contains__(self, name: object) -> bool:
        return name in self.fields

    def __getitem__(self, name: str) -> SchemaField:
        return self.fields[name]

    def __len__(self) -> int:
        return len(self.fields)

    @classmethod
    def from_dataclass(cls, cls_: type) -> ProposalSchema:
        """Build a schema from a dataclass: type from the annotation, and
        ``enum`` / ``lo`` / ``hi`` / ``items`` from ``field(metadata={...})``."""
        if not is_dataclass(cls_):
            raise TypeError(f"{cls_!r} is not a dataclass")
        hints = getattr(cls_, "__annotations__", {})
        out: list[SchemaField] = []
        for f in fields(cls_):
            ann = str(hints.get(f.name, f.type))
            kind = "str"
            if "float" in ann:
                kind = "float"
            elif "int" in ann:
                kind = "int"
            elif "bool" in ann:
                kind = "bool"
            elif "list" in ann or "List" in ann or "Sequence" in ann:
                kind = "list"
            md = dict(f.metadata or {})
            out.append(SchemaField(
                name=f.name, kind=kind,
                enum=tuple(md["enum"]) if md.get("enum") else None,
                lo=md.get("lo"), hi=md.get("hi"),
                items=tuple(md["items"]) if md.get("items") else None,
                required=f.default is MISSING and f.default_factory is MISSING,
            ))
        return cls(out)


@dataclass
class Proposal:
    """What came back from :func:`propose_and_check`.

    ``values`` are the kept, coerced, clipped entries; ``dropped`` lists every
    entry that was refused with its reason and what happened to it. ``problems``
    are the validators' complaints. ``accepted`` is ``not problems``: a
    proposal with a failed validator is still returned, so the caller can
    report why it was refused.
    """

    values: dict[str, Any] = field(default_factory=dict)
    dropped: list[dict[str, Any]] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    raw: str = ""
    conversation_id: int | None = None

    @property
    def accepted(self) -> bool:
        return not self.problems

    def __bool__(self) -> bool:
        return self.accepted and bool(self.values)


# --------------------------------------------------------------------------- json
_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.S)


def parse_json_object(raw: str) -> dict[str, Any]:
    """Parse the JSON object out of a model answer, tolerating text around it.

    Models wrap answers in prose ("Here is the configuration: {...}"), in
    Markdown fences, or in both; all three are accepted. Anything that is not
    an object raises, because a proposal has to be keyed.
    """
    text = (raw or "").strip()
    if not text:
        raise ValueError("the model returned nothing")
    fence = _FENCE.search(text)
    if fence:
        text = fence.group(1).strip()
    try:
        out = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError(f"the model did not return a JSON object: {text[:300]}") from None
        try:
            out = json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            raise ValueError(f"the model did not return valid JSON: {text[:300]}") from None
    if not isinstance(out, dict):
        raise ValueError(f"the model returned a {type(out).__name__}, not a JSON object")
    return out


# --------------------------------------------------------------------------- check
def _coerce_float(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("a boolean is not a number")
    return float(value)


def _coerce_int(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError("a boolean is not a number")
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError(f"{value} is not a whole number")
        return int(value)
    if isinstance(value, str) and re.fullmatch(r"[-+]?\d+", value.strip()):
        return int(value.strip())
    return int(value)


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    raise ValueError(f"{value!r} is not a yes/no answer")


def _coerce_text(value: Any) -> str:
    if isinstance(value, (dict, list, tuple, set)):
        raise ValueError(f"expected a string, got a {type(value).__name__}")
    return str(value)


_COERCE_FN = {"float": _coerce_float, "int": _coerce_int, "bool": _coerce_bool, "str": _coerce_text}


def _check_one(f: SchemaField, value: Any, dropped: list[dict[str, Any]]) -> Any:
    """Coerce one field, appending to ``dropped`` and returning ``None`` on refusal."""
    if f.kind == "list":
        if not isinstance(value, (list, tuple)):
            dropped.append({"key": f.name, "value": value, "reason": "expected a list"})
            return None
        items = list(value)
        if f.items is not None:
            kept = [v for v in items if v in f.items]
            for v in items:
                if v not in f.items:
                    dropped.append({"key": f.name, "value": v, "reason": "not one of the allowed values"})
            items = kept
        return items
    try:
        coerced = _COERCE_FN[f.kind](value)
    except (TypeError, ValueError) as exc:
        dropped.append({"key": f.name, "value": value, "reason": str(exc)})
        return None
    if f.enum is not None and coerced not in f.enum:
        dropped.append({"key": f.name, "value": coerced,
                        "reason": f"not one of {', '.join(str(e) for e in f.enum)}"})
        return None
    if f.lo is not None or f.hi is not None:
        lo = f.lo if f.lo is not None else coerced
        hi = f.hi if f.hi is not None else coerced
        clipped = min(max(coerced, lo), hi)
        if clipped != coerced:
            dropped.append({"key": f.name, "value": coerced,
                            "reason": f"clipped to [{lo:g}, {hi:g}]", "kept": clipped})
            coerced = clipped
    return coerced


Validator = Callable[[dict[str, Any]], str | Iterable[str] | None]


def propose_and_check(
    llm: LLMAssist,
    prompt: str,
    schema: ProposalSchema,
    validators: Sequence[Validator] = (),
    *,
    system: str = "",
    module: str = "unknown",
    json_schema: dict[str, Any] | None = None,
) -> Proposal:
    """Ask the model for a JSON proposal and keep only what the schema allows.

    Keys outside the schema are dropped, values outside an enum are dropped,
    numbers are clipped to their range (the clipping is recorded, not hidden),
    and every validator is run on what survived. Nothing raises for a bad
    answer: the :class:`Proposal` carries the reason, and ``accepted`` says
    whether it may be used.

    The exchange is logged with its verdict when ``llm.conversation_store`` is
    set, which is what makes the acceptance rate per module measurable and lets
    :mod:`pinneapple_llm.finetune` train only on answers that were accepted.
    """
    raw = llm.ask_text(prompt, system, module, json_mode=True, json_schema=json_schema)
    proposal = Proposal(raw=raw)
    try:
        payload = parse_json_object(raw)
    except ValueError as exc:
        proposal.problems.append(str(exc))
        return _record(llm, module, proposal)

    dropped = proposal.dropped
    values: dict[str, Any] = {}
    for key, value in payload.items():
        f = schema.fields.get(key)
        if f is None:
            dropped.append({"key": key, "value": value, "reason": "not a field of this proposal"})
            continue
        checked = _check_one(f, value, dropped)
        if checked is not None:
            values[key] = checked

    missing = [f.name for f in schema.fields.values() if f.required and f.name not in values]
    if missing:
        proposal.problems.append("missing required field(s): " + ", ".join(missing))

    for validator in validators:
        outcome = validator(values)
        if outcome is None:
            continue
        if isinstance(outcome, str):
            proposal.problems.append(outcome)
        else:
            proposal.problems.extend(str(p) for p in outcome)

    proposal.values = values
    return _record(llm, module, proposal)


def _record(llm: LLMAssist, module: str, proposal: Proposal) -> Proposal:
    """Attach the conversation id and write back whether the answer was accepted."""
    store = getattr(llm, "conversation_store", None)
    if store is None:
        return proposal
    proposal.conversation_id = getattr(store, "last_id", None)
    record = getattr(store, "record_verdict", None)
    if record is not None and proposal.conversation_id is not None:
        record(
            proposal.conversation_id,
            accepted=proposal.accepted,
            validation={"dropped": proposal.dropped, "problems": proposal.problems},
        )
    return proposal
