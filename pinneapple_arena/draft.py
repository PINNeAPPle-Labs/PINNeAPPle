"""Drafting an :class:`ArenaConfig` from a description -- preset, models and
training parameters -- with every part checked against the real catalogues
before anything runs.

Why the draft is constrained rather than generated
--------------------------------------------------
Handed the whole config shape, a model can write a PDE residual string,
boundary-condition dicts and model names that look plausible and mean
nothing: a model key no architecture answers to, a preset parameter its
factory does not accept, a number that is physically impossible. So each
part of the draft is chosen from something that already exists, and
checked mechanically:

* the preset comes from :func:`pinneapple_llm.draft_problem`, which checks
  the name and every kwarg against the registered
  ``pinneapple_physics.pde_environment.presets``;
* model types come from :class:`pinneapple_neural.architectures.ModelRegistry`
  and nothing else -- an unknown key is dropped and reported;
* the rest (which built-in benchmark supplies the data, how many epochs,
  the learning rate, the collocation-point counts) comes through
  :func:`pinneapple_llm.assist.propose_and_check`, so numbers are coerced
  and clipped to their range and unknown keys are reported;
* the assembled dict is parsed by :meth:`ArenaConfig.from_dict` -- that is
  the schema -- and the preset it names is run through
  :class:`pinneapple_llm.guardrail.PhysicsGuardrail`'s parameter check,
  which needs no trained model.

A description whose PDE no preset implements has no second invention path
here. It goes to
:func:`pinneapple_problemdesign.preset_authoring.draft_preset`, which
compiles the proposal with the real symbolic-PDE machinery and runs a
manufactured-solution check; the result comes back as ``new_pde`` data for
a human. It deliberately does not come back as a runnable ``ArenaConfig``:
``draft_preset`` produces free-text boundary conditions, and no
``ArenaConfig`` field can carry a PDE string, so the honest output is the
checked draft plus the step that remains (formalise it with
:func:`pinneapple_arena.define_problem`).

Config proposals are longer than the 1024-token default the old call path
applied. #540 (closed) took ``max_tokens`` and ``json_schema`` through
``call_llm`` for every provider, so a draft like this no longer needs a
per-caller ``max_tokens`` workaround.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pinneapple_llm.assist import (
    LLMAssist,
    Proposal,
    ProposalSchema,
    SchemaField,
    propose_and_check,
)
from pinneapple_llm.draft import DraftResult, draft_problem
from pinneapple_llm.guardrail import GuardrailReport, PhysicsGuardrail

from .config import ArenaConfig

if TYPE_CHECKING:
    from pinneapple_problemdesign.preset_authoring import DraftedPreset

__all__ = ["ArenaDraft", "draft_arena_config"]

_SYSTEM_PROMPT = """You are configuring a PINNeAPPle Arena benchmark run, not \
writing physics code or a governing equation. The physics preset has already \
been chosen for you; you choose which built-in benchmark supplies the data, \
which models compete, and how they are trained. Respond with a single JSON \
object and nothing else:

{"problem": "<one built-in benchmark name>", "models": ["<registry keys>"], \
"epochs": 2000, "lr": 0.001, "hidden": [128, 128, 128], "grid_n": 40, \
"n_col": 2000, "n_bc": 500, "reasoning": "<one sentence>"}

Rules:
- Use only the names and keys listed below, spelled exactly as given. Never \
invent one; one that is not listed is dropped.
- "models": two to four keys from AVAILABLE MODEL KEYS, chosen for this \
physics and problem size.
- "epochs" and "lr" are shared by every model in the run.
- "hidden" is the layer widths of the point-wise neural networks; leave it \
out for operator and graph models.
- Omit a key rather than guess a value you have no grounds for.
"""


@dataclass
class ArenaDraft:
    """What :func:`draft_arena_config` came back with.

    ``config`` is ``None`` whenever anything was refused, and ``problems``
    says what and why -- a rejected draft is reported, never repaired into
    something runnable. ``dropped`` is the
    :attr:`pinneapple_llm.assist.Proposal.dropped` list: unknown model keys,
    numbers outside their range, keys that are not part of the proposal.
    ``config_dict`` is the dict :meth:`ArenaConfig.from_dict` accepted, so a
    caller can write it out as YAML. ``guardrail`` is the pre-training
    ``PhysicsGuardrail`` report; ``new_pde`` is the
    manufactured-solution-checked draft when no preset fitted.
    """

    problems: list[str] = field(default_factory=list)
    config: ArenaConfig | None = None
    config_dict: dict[str, Any] = field(default_factory=dict)
    preset: str | None = None
    preset_kwargs: dict[str, Any] = field(default_factory=dict)
    preset_reasoning: str = ""
    reasoning: str = ""
    dropped: list[dict[str, Any]] = field(default_factory=list)
    guardrail: GuardrailReport | None = None
    new_pde: DraftedPreset | None = None
    proposal: Proposal | None = None

    @property
    def accepted(self) -> bool:
        """A config exists and nothing about it was refused."""
        return self.config is not None and not self.problems


def draft_arena_config(
    description: str,
    *,
    llm: LLMAssist | None = None,
    allow_new_pde: bool = True,
) -> ArenaDraft:
    """Draft an :class:`ArenaConfig` for ``description``, or say why not.

    Parameters
    ----------
    description : the problem in the user's own words.
    llm : the model to ask. ``None`` returns an :class:`ArenaDraft` whose
        ``problems`` say no model is configured -- there is no default
        provider, because a configuration the caller did not choose is not
        one they can vouch for.
    allow_new_pde : when no preset fits, draft a governing PDE with
        :func:`pinneapple_problemdesign.preset_authoring.draft_preset` (and
        its manufactured-solution check) instead of stopping. With
        ``False``, "nothing fits" is simply a refusal.

    Never raises for a bad draft: everything the model proposed that did not
    survive a check is in ``dropped``/``problems``, and ``accepted`` says
    whether the result may be run.
    """
    if llm is None:
        return ArenaDraft(problems=[
            "no model configured: pass llm=pinneapple_llm.LLMAssist(provider=..., model=...)"
            " (a default provider would be a configuration nobody chose)"
        ])

    try:
        preset = draft_problem(description, llm=llm)
    except ValueError as exc:
        return ArenaDraft(problems=[f"the preset draft was refused: {exc}"])
    if preset.preset is None:
        return _new_pde_draft(description, llm, preset, allow_new_pde)

    proposal = propose_and_check(
        llm,
        _build_prompt(description, preset),
        _proposal_schema(),
        (_check_hidden,),
        system=_SYSTEM_PROMPT,
        module="pinneapple_arena.draft",
    )
    problems = list(proposal.problems)
    if not proposal.values.get("models"):
        problems.append("no model was kept: the draft named none of the registered model keys")

    draft = ArenaDraft(
        problems=problems,
        preset=preset.preset,
        preset_kwargs=dict(preset.kwargs),
        preset_reasoning=preset.reasoning,
        reasoning=proposal.values.get("reasoning", ""),
        dropped=list(proposal.dropped),
        proposal=proposal,
    )
    if problems:
        return draft

    draft.config_dict = _config_dict(proposal.values, preset)
    try:
        draft.config = ArenaConfig.from_dict(draft.config_dict)
    except Exception as exc:  # from_dict IS the schema: a draft it cannot read is not usable
        draft.problems.append(f"ArenaConfig.from_dict refused the draft: {exc}")
        return draft

    draft.guardrail = _guard_preset(preset, draft.problems)
    if draft.guardrail is None or not draft.guardrail.trustworthy:
        draft.config = None
    return draft


def _proposal_schema() -> ProposalSchema:
    """The keys the draft may carry, with the catalogues they are checked
    against: registered model keys for ``models``, the built-in benchmarks
    for ``problem``, and a range for every number a run is built from."""
    from pinneapple_neural.architectures.registry import ModelRegistry

    from .problems import list_problems

    return ProposalSchema([
        SchemaField("problem", kind="str", enum=tuple(list_problems()), required=True),
        SchemaField("models", kind="list", items=tuple(ModelRegistry.list()), required=True),
        SchemaField("epochs", kind="int", lo=100, hi=200_000),
        SchemaField("lr", kind="float", lo=1e-6, hi=1e-1),
        SchemaField("hidden", kind="list"),
        SchemaField("grid_n", kind="int", lo=16, hi=256),
        SchemaField("n_col", kind="int", lo=100, hi=50_000),
        SchemaField("n_bc", kind="int", lo=20, hi=10_000),
        SchemaField("reasoning", kind="str"),
    ])


def _check_hidden(values: dict[str, Any]) -> str | None:
    """Refuse layer widths that are not widths, and drop them rather than
    pass them to the network builder."""
    hidden = values.get("hidden")
    if hidden is None:
        return None
    if hidden and all(isinstance(h, int) and 1 <= h <= 8192 for h in hidden):
        return None
    del values["hidden"]
    return "hidden must be a list of layer widths (positive integers); it was dropped"


def _build_prompt(description: str, preset: DraftResult) -> str:
    from pinneapple_neural.architectures.registry import ModelRegistry

    from .problems import list_problems

    return (
        f"USER REQUEST:\n{description}\n\n"
        f"PHYSICS PRESET ALREADY CHOSEN (its parameters; do not change them):\n"
        f"{preset.preset} {json.dumps(preset.kwargs, sort_keys=True)}\n\n"
        f"AVAILABLE BUILT-IN BENCHMARKS (the \"problem\" field -- one of these supplies the "
        f"training and evaluation data):\n{json.dumps(list_problems())}\n\n"
        f"AVAILABLE MODEL KEYS (the \"models\" field):\n{json.dumps(ModelRegistry.list())}\n"
    )


def _config_dict(values: dict[str, Any], preset: DraftResult) -> dict[str, Any]:
    """Assemble the config dict from what survived, leaving every default
    the draft said nothing about to :meth:`ArenaConfig.from_dict`."""
    from pinneapple_neural.architectures.registry import ModelRegistry

    training = {k: values[k] for k in ("epochs", "lr") if k in values}
    network = {"hidden": list(values["hidden"])} if "hidden" in values else {}
    models = [
        {
            "name": ModelRegistry.spec(key).name,
            "type": key,
            "network": dict(network),
            "training": dict(training),
        }
        for key in values["models"]
    ]
    problem: dict[str, Any] = {
        "name": values["problem"],
        "physics_preset": preset.preset,
        "params": dict(preset.kwargs),
    }
    problem.update({k: values[k] for k in ("grid_n", "n_col", "n_bc") if k in values})
    return {"problem": problem, "models": models}


def _guard_preset(preset: DraftResult, problems: list[str]) -> GuardrailReport | None:
    """Run the guardrail's parameter check on the preset the draft chose.

    There is no trained model at draft time, so this is the only check that
    applies -- and it is the one that catches a preset parameter that is
    impossible before a run is built from it (negative viscosity, an
    inconsistent ``alpha = k/(rho*cp)``).
    """
    from pinneapple_physics import get_preset

    try:
        spec = get_preset(preset.preset, **preset.kwargs)
    except Exception as exc:
        problems.append(f"the drafted preset could not be built: {exc}")
        return None
    # ``check_parameters`` answers one ``CheckResult`` -- the only check that runs before there is a model --, and
    # the draft carries the report shape so a caller reads ``.checks`` and ``.trustworthy`` as with any guardrail
    report = GuardrailReport(checks=[PhysicsGuardrail(spec).check_parameters()])
    if not report.trustworthy:
        problems.append(report.as_error().args[0])
    return report


def _new_pde_draft(
    description: str,
    llm: LLMAssist,
    preset: DraftResult,
    allow_new_pde: bool,
) -> ArenaDraft:
    """No preset fits: the only route to a new PDE is ``draft_preset``, with
    its manufactured-solution check, and its result is data rather than a
    config (see the module docstring)."""
    # imported here: preset_authoring pulls in sympy and torch, and the rest
    # of this module is only the catalogues and one JSON proposal
    from pinneapple_problemdesign.preset_authoring import PresetDraftError, draft_preset

    draft = ArenaDraft(preset_reasoning=preset.reasoning)
    if not allow_new_pde:
        draft.problems.append(
            f"no preset fits this description ({preset.reasoning}) and drafting a new PDE was not allowed"
        )
        return draft
    try:
        new_pde = draft_preset(description, llm=llm)
    except PresetDraftError as exc:
        draft.problems.append(f"the proposed PDE was refused at {exc.stage}: {exc.message}")
        return draft

    draft.new_pde = new_pde
    check = new_pde.verification_result
    if not new_pde.is_verified:
        draft.problems.append(
            f"the proposed PDE failed the manufactured-solution check "
            f"(RMS residual {check.residual_at_exact_solution:.3g} >= tolerance {check.tolerance:.3g}); "
            f"it is kept as new_pde.is_verified=False for inspection, not used"
        )
        return draft

    draft.problems.append(
        "the proposed PDE passed the manufactured-solution check but is not a registered preset, and "
        "an ArenaConfig cannot carry a PDE string or boundary conditions -- formalise it with "
        "pinneapple_arena.define_problem (its boundary conditions are free text in new_pde.proposed_bcs) "
        "and draft again"
    )
    return draft
