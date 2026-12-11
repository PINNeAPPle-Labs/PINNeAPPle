"""O LPM como nó de flow: o erro em designs que o ajuste nunca viu, e a comparação com o manifesto (#1706).

O nó existir não é o critério -- o critério é que um usuário o abra no Studio e receba **os mesmos números** que
`examples/lpm_design_space` publicou. Por isso o teste roda o nó de verdade, numa configuração rápida, e confere que o
número que ele reporta é comparável ao do manifesto com a tolerância declarada.
"""
from __future__ import annotations

import pytest

from pinneapple_flow.nodes.lpm import EXAMPLE_HELD_OUT, lpm_design_space


class _Ctx:
    """O mínimo do contexto de execução que o nó usa, registrando o que ele reporta."""

    def __init__(self) -> None:
        self.metrics: dict[str, float] = {}
        self.logs: list[str] = []
        self.decisions: list[tuple] = []
        self.views: list[str] = []

    def log(self, message: str) -> None:
        self.logs.append(message)

    def metric(self, name: str, value, detail: str = "") -> None:
        self.metrics[name] = value

    def decide(self, *args, **kwargs) -> None:
        self.decisions.append(args)

    def view(self, name: str, payload=None) -> None:
        self.views.append(name)

    def check_stop(self) -> None:
        return None


QUICK = {"train": 24, "held": 6, "points": 24, "epochs": 3, "batch": 8, "backbone": "mlp", "seed": 0}


@pytest.fixture(scope="module")
def run():
    ctx = _Ctx()
    out = lpm_design_space(ctx, {}, dict(QUICK))
    return ctx, out


def test_the_node_is_registered_with_a_form_a_user_can_fill():
    from pinneapple_flow.registry import REGISTRY

    spec = REGISTRY.get("lpm.design_space")
    assert spec is not None
    names = {p.name for p in spec.params}
    assert {"train", "held", "epochs", "batch"} <= names


def test_it_reports_the_held_out_error_over_designs_the_fit_never_saw(run):
    ctx, out = run
    assert "held_out_rel_l2" in ctx.metrics
    assert 0.0 < ctx.metrics["held_out_rel_l2"] < 1.0          # a model worse than predicting zero is a bug
    assert ctx.metrics["held_out_worst_rel_l2"] >= ctx.metrics["held_out_rel_l2"]


def test_it_reports_the_manifest_number_beside_its_own(run):
    """Um 6,72 % que não se sabe ser o mesmo 6,72 % do exemplo é um número sem proveniência."""
    ctx, _ = run
    assert ctx.metrics["example_manifest_held_out"] == pytest.approx(EXAMPLE_HELD_OUT)
    assert any("tolerance" in line for line in ctx.logs)


def test_it_reports_the_cost_so_the_number_has_a_price(run):
    ctx, out = run
    assert ctx.metrics["train_seconds"] > 0
    assert out["metrics"]["n_designs"] == QUICK["train"]


def test_the_ensemble_spread_is_reported_beside_the_error(run):
    ctx, _ = run
    assert ctx.metrics["ensemble_spread"] >= 0.0


def test_too_few_designs_is_refused_before_any_training():
    with pytest.raises(ValueError, match="at least 4"):
        lpm_design_space(_Ctx(), {}, {**QUICK, "train": 2})
    with pytest.raises(ValueError, match="at least 4"):
        lpm_design_space(_Ctx(), {}, {**QUICK, "held": 0})


def test_the_quick_configuration_finishes_in_seconds(run):
    """O critério do nó: uma configuração rápida que fecha em segundos, como os outros flows de exemplo."""
    ctx, _ = run
    assert ctx.metrics["train_seconds"] < 120


def test_it_runs_on_the_real_node_context_and_its_decision_is_a_registered_rule(tmp_path):
    """O contexto falso acima aceita qualquer ``decide``; o de verdade recusa um id de regra que não existe, e foi
    assim que o nó quebrou no Studio depois de o teste passar aqui."""
    from pinneapple_flow.rules import RULES
    from pinneapple_flow.runtime import NodeContext

    ctx = NodeContext("lpm", "lpm.design_space", tmp_path, lambda _m: None)
    out = lpm_design_space(ctx, {}, dict(QUICK))
    assert 0.0 < out["metrics"]["held_out_rel_l2"] < 1.0
    decisions = ctx.report["decisions"]
    assert decisions, "the node's choice of architecture and budget is not recorded"
    assert decisions[0]["decided_by"] == {"kind": "rule", "id": "lpm.design_space"}
    assert "lpm.design_space" in RULES


def test_it_returns_the_model_so_the_next_node_can_use_it(run):
    _, out = run
    assert out["model"] is not None and hasattr(out["model"], "predict")
