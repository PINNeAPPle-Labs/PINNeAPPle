"""LLM-assisted ``ProblemSpec`` drafting -- deliberately constrained to
selecting and parametrising one of PINNeAPPle's own already-implemented,
already-testable presets, never to inventing new PDE machinery from
scratch.

This constraint is the actual point, not a limitation to work around: an
LLM asked to "write CFD code" freely can silently fabricate boundary
conditions or produce code that runs while violating conservation, with no
mechanism to catch it. Restricted to *choosing among a known preset
catalog* (``pinneapple_physics.list_presets()``) and filling in the
numeric parameters a human would otherwise pass to ``get_preset(name,
**kwargs)`` by hand, the LLM's only possible failure modes are (a) picking
a preset that doesn't match the user's actual problem, or (b) picking
physically-wrong parameter values -- both of which
``pinneapple_llm.guardrail.PhysicsGuardrail`` (a fixed, re-computed
residual + parameter-sanity check, not a language model's confidence) can
catch mechanically, downstream of this module and independent of it. This
module never asks the LLM to write or approve physics; it asks it to name
one.

Provider-agnostic: ``"anthropic"``/``"openai"`` (optional deps, bring your
own API key) or ``"ollama"`` (a local model, no API key, no data leaves
your machine -- see ``local_llm.py``). ``pip install "pinneapple[llm]"``
for the hosted providers' SDKs; ``ollama`` needs only ``requests`` (a
common transitive dependency already) plus a local Ollama install.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ._dispatch import call_llm

if TYPE_CHECKING:
    from .assist import LLMAssist

_SYSTEM_PROMPT = """You are selecting a physics problem preset for the \
PINNeAPPle library, not writing simulation code. You MUST respond with a \
single JSON object and nothing else, of the exact form:

{"preset": "<one name from the provided list>", "kwargs": {"<param>": <value>, ...}, "reasoning": "<one sentence>"}

Rules:
- "preset" MUST be exactly one of the names in the AVAILABLE PRESETS list \
given to you. Never invent a name that is not in that list.
- "kwargs" MUST only contain parameter names that preset's own signature \
accepts (you are told each preset's accepted kwargs). Never invent a \
parameter name.
- If nothing in the list is a reasonable match for the user's request, \
respond with {"preset": null, "kwargs": {}, "reasoning": "<why nothing fits>"} \
instead of guessing.
"""


@dataclass
class DraftResult:
    preset: str | None
    kwargs: dict[str, Any]
    reasoning: str
    raw_response: str


def _preset_catalog() -> list[dict[str, Any]]:
    """Every registered preset name + its factory function's accepted
    kwargs (introspected, not hand-maintained -- stays in sync with
    ``pinneapple_physics.pde_environment.presets`` automatically)."""
    import inspect
    from pinneapple_physics.pde_environment.presets import registry as _registry_mod

    names = _registry_mod.list_presets()  # triggers _auto_register() internally
    catalog = []
    for name in names:
        fn = _registry_mod._REGISTRY.get(name)
        try:
            sig = inspect.signature(fn) if fn is not None else None
            params = [p for p in sig.parameters if p not in ("self",)] if sig is not None else []
        except (TypeError, ValueError):
            params = []
        catalog.append({"name": name, "accepted_kwargs": params})
    return catalog


def draft_problem(
    description: str,
    *,
    llm: "LLMAssist | None" = None,
    provider: str = "anthropic",
    model: str | None = None,
    api_key: str | None = None,
    conversation_store=None,
) -> DraftResult:
    """Ask an LLM to pick + parametrise a ``ProblemSpec`` preset for a
    natural-language problem description.

    Does NOT build or return a ``ProblemSpec`` itself -- call
    ``pinneapple_physics.get_preset(result.preset, **result.kwargs)``
    yourself once you've looked at ``result.reasoning`` (this module
    deliberately does not chain straight into training without that
    human-in-the-loop look, since the LLM's *preset choice* -- unlike its
    parameter values -- is not something ``PhysicsGuardrail`` can check
    for you: a residual can be numerically small for a preset that solves
    the wrong problem entirely).

    Parameters
    ----------
    description : natural-language problem description.
    llm : an :class:`pinneapple_llm.assist.LLMAssist`, which replaces the
        four ``provider``/``model``/``api_key``/``conversation_store``
        arguments below (they are kept for callers that predate it).
    provider : ``"anthropic"``, ``"openai"``, or ``"ollama"`` (local).
    model : provider model name; a reasonable current default is used if
        not given.
    api_key : falls back to ``ANTHROPIC_API_KEY``/``OPENAI_API_KEY`` env
        vars if not given (the respective SDK's own default behaviour);
        unused for ``"ollama"``.
    conversation_store : optional ``ConversationStore`` (see
        ``conversation_store.py``) to log this call to.

    Returns
    -------
    :class:`DraftResult` -- ``preset`` is ``None`` if the model judged no
    preset a reasonable fit; check that before using ``.kwargs``.

    Raises
    ------
    ValueError
        If the LLM's response isn't valid JSON, or names a preset or
        kwarg not in the actual registered catalog (i.e. it hallucinated
        one anyway, despite the constrained prompt -- this is checked
        mechanically here, not trusted).
    """
    catalog = _preset_catalog()
    catalog_names = {c["name"] for c in catalog}

    prompt = (
        f"USER REQUEST:\n{description}\n\n"
        f"AVAILABLE PRESETS (name and accepted kwargs):\n{json.dumps(catalog, indent=2)}\n"
    )

    raw = (
        llm.ask_text(prompt, _SYSTEM_PROMPT, "pinneapple_llm.draft_problem", json_mode=True)
        if llm is not None else
        call_llm(
            prompt, provider=provider, model=model, api_key=api_key, system=_SYSTEM_PROMPT,
            json_mode=True, module="pinneapple_llm.draft_problem", conversation_store=conversation_store,
        )
    )

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"LLM did not return valid JSON:\n{raw}") from e

    preset = parsed.get("preset")
    kwargs = parsed.get("kwargs", {}) or {}
    reasoning = parsed.get("reasoning", "")

    if preset is not None:
        if preset not in catalog_names:
            raise ValueError(
                f"LLM named preset '{preset}', which is not in the actual registered catalog "
                f"({sorted(catalog_names)}) -- refusing to use a hallucinated preset name."
            )
        accepted = next(c["accepted_kwargs"] for c in catalog if c["name"] == preset)
        unknown = set(kwargs) - set(accepted)
        if unknown:
            raise ValueError(
                f"LLM proposed kwargs {sorted(unknown)} that preset '{preset}' does not accept "
                f"(accepted: {accepted}) -- refusing to use hallucinated parameters."
            )

    return DraftResult(preset=preset, kwargs=kwargs, reasoning=reasoning, raw_response=raw)


class DraftRejected(ValueError):
    """No acceptable draft after every attempt; ``.attempts`` lists why each one was refused."""

    def __init__(self, message: str, attempts: list[str]):
        super().__init__(message)
        self.attempts = attempts


def check_kwargs_in_bounds(kwargs: dict[str, Any], bounds: dict[str, tuple]) -> dict[str, float]:
    """Coerce drafted kwargs to finite floats and check each one against ``bounds`` ({name: (lo, hi)}).

    ``draft_problem`` only checks that preset and kwarg NAMES exist; a small model also returns numbers as
    strings, in the wrong units or out of physical range (seen with llama3.2:3b drafting a J2 orbit:
    ``mu="398600441800000"`` in m^3/s^2 and ``e=1``). Raises ``ValueError`` naming the first bad kwarg.
    """
    import math

    out: dict[str, float] = {}
    for k, v in kwargs.items():
        try:
            fv = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"kwarg {k!r}={v!r} is not numeric") from None
        if not math.isfinite(fv):
            raise ValueError(f"kwarg {k!r}={fv} is not finite")
        if k in bounds:
            lo, hi = bounds[k]
            if not lo <= fv <= hi:
                raise ValueError(f"kwarg {k!r}={fv} is outside the accepted range [{lo}, {hi}]")
        out[k] = fv
    return out


def draft_preset_kwargs(
    description: str,
    expected_preset: str,
    *,
    bounds: dict[str, tuple] | None = None,
    provider: str = "ollama",
    model: str | None = None,
    api_key: str | None = None,
    max_attempts: int = 4,
) -> tuple:
    """Draft kwargs for ONE known preset: retry ``draft_problem`` until it picks ``expected_preset`` with kwargs
    that pass :func:`check_kwargs_in_bounds`. Returns ``(kwargs, reasoning, attempts_used)``; raises
    :class:`DraftRejected` after ``max_attempts`` refusals (a wrong preset, no fit, a hallucinated name or an
    out-of-range value each count as one)."""
    reasons: list[str] = []
    for attempt in range(1, max_attempts + 1):
        try:
            draft = draft_problem(description, provider=provider, model=model, api_key=api_key)
        except ValueError as e:
            reasons.append(f"rejected: {e}")
            continue
        if draft.preset is None:
            reasons.append(f"no preset judged a fit: {draft.reasoning}")
            continue
        if draft.preset != expected_preset:
            reasons.append(f"chose preset {draft.preset!r}, not {expected_preset!r}")
            continue
        try:
            return check_kwargs_in_bounds(draft.kwargs, bounds or {}), draft.reasoning, attempt
        except ValueError as e:
            reasons.append(f"kwargs out of range: {e}")
    raise DraftRejected(f"no acceptable {expected_preset!r} draft after {max_attempts} attempts; last: "
                        f"{reasons[-1] if reasons else 'none'}", reasons)
