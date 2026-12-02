"""Arena config drafting: the catalogues it draws from, the ``from_dict`` schema,
``PhysicsGuardrail`` on the preset, and the manufactured-solution gate on a new
PDE -- with the model stubbed through ``LLMAssist(call=...)``, so no server is
needed and the checks that run are the real ones.
"""
from __future__ import annotations

import json

from pinneapple_arena.config import ArenaConfig
from pinneapple_arena.draft import draft_arena_config
from pinneapple_llm.assist import LLMAssist

PRESET_REPLY = {"preset": "burgers_1d", "kwargs": {"nu": 0.01}, "reasoning": "1-D viscous Burgers"}
PROPOSAL_REPLY = {
    "problem": "burgers_1d",
    "models": ["vanilla_pinn", "siren"],
    "epochs": 3000,
    "lr": 1e-3,
    "hidden": [64, 64, 64],
    "grid_n": 40,
    "n_col": 1500,
    "n_bc": 300,
    "reasoning": "two point-wise networks for a smooth 1-D solution",
}
NO_PRESET_REPLY = {"preset": None, "kwargs": {}, "reasoning": "no registered preset covers this"}


def _stub(*replies):
    """An ``LLMAssist`` answering the preset draft and the config proposal in
    order, plus the prompts it was asked."""
    queue = list(replies)
    prompts: list[str] = []

    def call(prompt: str, system: str = "") -> str:
        prompts.append(prompt)
        reply = queue[min(len(prompts), len(queue)) - 1]
        return reply if isinstance(reply, str) else json.dumps(reply)

    return LLMAssist(call=call), prompts


def _pde(residual: str) -> dict:
    return {"coords": ["x"], "fields": ["u"], "params": {}, "pde_residual": residual,
            "boundary_conditions": ["u(0) = 0"], "initial_conditions": []}


def test_a_valid_draft_is_an_arena_config_from_dict_accepts():
    llm, prompts = _stub(PRESET_REPLY, PROPOSAL_REPLY)
    draft = draft_arena_config("a viscous shock in a 1-D tube", llm=llm)

    assert draft.accepted and draft.problems == [] and draft.dropped == []
    assert isinstance(draft.config, ArenaConfig)
    assert ArenaConfig.from_dict(draft.config_dict) == draft.config  # the draft is the schema's own input
    assert draft.config.problem.name == "burgers_1d"
    assert draft.config.problem.physics_preset == "burgers_1d"
    assert draft.config.problem.params == {"nu": 0.01}
    assert [m.type for m in draft.config.models] == ["vanilla_pinn", "siren"]
    assert draft.config.models[0].training.epochs == 3000
    assert draft.config.models[0].network.hidden == [64, 64, 64]
    assert draft.preset_reasoning == "1-D viscous Burgers"
    assert "AVAILABLE MODEL KEYS" in prompts[1] and "vanilla_pinn" in prompts[1]


def test_the_preset_runs_through_the_guardrail_before_use():
    llm, _ = _stub({**PRESET_REPLY, "kwargs": {"nu": -1.0}}, PROPOSAL_REPLY)
    draft = draft_arena_config("a viscous shock in a 1-D tube", llm=llm)

    assert not draft.accepted and draft.config is None
    assert [c.name for c in draft.guardrail.checks] == ["dimensional_analysis"]
    assert not draft.guardrail.trustworthy
    assert any("nu=-1.0" in p for p in draft.problems)


def test_a_model_outside_the_registry_is_dropped_and_reported():
    llm, _ = _stub(PRESET_REPLY, {**PROPOSAL_REPLY, "models": ["vanilla_pinn", "quantum_pinn_9000"]})
    draft = draft_arena_config("a viscous shock in a 1-D tube", llm=llm)

    assert draft.accepted  # one invented name does not throw away an otherwise usable draft
    assert [m.type for m in draft.config.models] == ["vanilla_pinn"]
    assert {"key": "models", "value": "quantum_pinn_9000"}.items() <= draft.dropped[0].items()
    assert draft.dropped[0]["reason"] == "not one of the allowed values"


def test_a_new_pde_does_not_bypass_the_manufactured_solution_check():
    # exact solution sin(pi*x) satisfies u'' + pi^2 u, but not u'' - u
    passing = _pde("Derivative(u(x), x, 2) + pi**2 * u(x)")
    failing = _pde("Derivative(u(x), x, 2) - u(x)")

    llm, _ = _stub(NO_PRESET_REPLY, failing)
    refused = draft_arena_config("a 1-D wave with sixth-order dispersion", llm=llm)
    assert not refused.accepted and refused.config is None
    assert refused.new_pde is not None and not refused.new_pde.is_verified
    assert refused.new_pde.verification_result.residual_at_exact_solution >= 1e-4
    assert any("manufactured-solution" in p for p in refused.problems)

    llm, _ = _stub(NO_PRESET_REPLY, passing)
    verified = draft_arena_config("a 1-D wave with sixth-order dispersion", llm=llm)
    assert verified.new_pde.is_verified
    # still not a config: no ArenaConfig field can carry a PDE string or free-text BCs
    assert verified.config is None and not verified.accepted
    assert any("define_problem" in p for p in verified.problems)


def test_a_new_pde_is_not_drafted_when_not_allowed():
    llm, prompts = _stub(NO_PRESET_REPLY, _pde("Derivative(u(x), x, 2) + pi**2 * u(x)"))
    draft = draft_arena_config("a 1-D wave with sixth-order dispersion", llm=llm, allow_new_pde=False)

    assert draft.config is None and draft.new_pde is None
    assert len(prompts) == 1  # only the preset draft ran; nothing was asked to invent a PDE
    assert any("not allowed" in p for p in draft.problems)


def test_without_a_model_the_draft_says_so_instead_of_inventing_one():
    draft = draft_arena_config("a viscous shock in a 1-D tube")

    assert draft.config is None and not draft.accepted
    assert draft.problems and "no model configured" in draft.problems[0]
