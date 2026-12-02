"""O DOE: os quatro métodos, a grade que promete cobertura, as restrições físicas e o laço de aquisição.

A pergunta que estes testes fazem não é "o amostrador devolveu n pontos?", é "o que ele prometeu, ele cumpriu?": a
grade cobre todos os cantos, a baixa discrepância tem vizinho mais próximo mais longe que o sorteio no mesmo espaço,
toda amostra com restrição satisfaz a restrição, e uma restrição que não cabe no espaço falha **dizendo a taxa de
aceitação** em vez de devolver menos pontos.
"""
from __future__ import annotations

import pytest

from pinneapple_neural.lpm_case import doe


@pytest.fixture()
def space() -> doe.Space:
    return doe.Space({"chord": (0.2, 1.5), "span": (0.5, 6.0), "alpha": (-4.0, 12.0)})


def test_the_three_random_methods_return_the_requested_number_of_points(space):
    for method in ("lhs", "sobol", "random"):
        design = doe.design(space, 16, method=method, seed=4)
        assert len(design.points) == 16
        assert design.acceptance == 1.0
        assert all(space.contains(point) for point in design.points)


def test_low_discrepancy_leaves_a_larger_gap_than_a_plain_draw(space):
    """No mesmo espaço e no mesmo número de pontos, o vizinho mais próximo do LHS é mais longe que o do sorteio."""
    lhs = doe.design(space, 24, method="lhs", seed=7)
    random = doe.design(space, 24, method="random", seed=7)
    assert lhs.spacing()["min"] > random.spacing()["min"]


def test_the_grid_covers_every_corner_and_says_how_many_it_made(space):
    design = doe.design(space, 8, method="full_factorial")
    assert len(design.points) == 8                     # 2 níveis em 3 dimensões
    corners = {tuple(round(point[name], 6) for name in space.names) for point in design.points}
    assert len(corners) == 8
    # todos os cantos das três faixas: os dois extremos de cada parâmetro aparecem
    for name in space.names:
        assert {round(point[name], 6) for point in design.points} == {round(space.bounds[name][0], 6),
                                                                     round(space.bounds[name][1], 6)}


def test_an_unknown_method_is_refused_with_the_list_of_known_ones(space):
    with pytest.raises(ValueError, match="conhecidos"):
        doe.design(space, 4, method="halton-do-norte")


def test_a_linear_constraint_is_never_violated_by_the_design(space):
    physical = doe.LinearConstraint({"chord": 3.0, "span": -1.0}, 0.0, note="span >= 3·chord")
    design = doe.design(space, 12, method="lhs", seed=2, constraints=[physical])
    assert len(design.points) == 12
    assert all(point["span"] >= 3.0 * point["chord"] for point in design.points)
    assert 0.0 < design.acceptance <= 1.0


def test_a_ratio_constraint_between_two_parameters(space):
    ratio = doe.RangeConstraint("span", "chord", low=2.0, high=8.0, note="alongamento entre 2 e 8")
    design = doe.design(space, 10, method="random", seed=3, constraints=[ratio])
    for point in design.points:
        assert 2.0 * point["chord"] <= point["span"] <= 8.0 * point["chord"]


def test_a_forbidden_combination_is_respected(space):
    low_incidence_short_span = doe.ForbiddenCombination({"alpha": (-4.0, -2.0), "span": (0.5, 3.0)},
                                                        note="incidência baixa com vão curto")
    design = doe.design(space, 12, method="lhs", seed=5, constraints=[low_incidence_short_span])
    assert len(design.points) == 12
    assert not any(-4.0 <= point["alpha"] <= -2.0 and 0.5 <= point["span"] <= 3.0 for point in design.points)
    # e o espaço continua majoritariamente viável: a restrição recusa uma esquina, não o espaço
    assert design.acceptance > 0.8


def test_an_impossible_constraint_fails_with_the_acceptance_rate_and_the_culprit(space):
    never = doe.CallableConstraint(lambda point: False, "nada é possível")
    with pytest.raises(RuntimeError) as error:
        doe.design(space, 5, method="random", constraints=[never])
    message = str(error.value)
    assert "nada é possível" in message
    assert "aceitação" in message


def test_the_feasible_fraction_measures_the_space_and_not_the_draw(space):
    loose = doe.feasible_fraction(space, [], n=400)
    tight = doe.LinearConstraint({"chord": 1.0}, 0.3, note="corda <= 0,3 m")
    constrained = doe.feasible_fraction(space, [tight], n=400)
    assert loose["fraction"] == 1.0
    assert 0.0 < constrained["fraction"] < 1.0
    assert constrained["accepted"] < constrained["drawn"]


def test_the_design_is_reproducible_with_the_same_seed(space):
    first = doe.design(space, 8, method="lhs", seed=11)
    second = doe.design(space, 8, method="lhs", seed=11)
    other = doe.design(space, 8, method="lhs", seed=12)
    assert first.points == second.points
    assert first.points != other.points


def test_the_design_record_keeps_the_constraints_and_the_spacing(space):
    constraint = doe.LinearConstraint({"chord": 2.0, "span": -1.0}, 0.0)
    record = doe.design(space, 6, method="lhs", seed=1, constraints=[constraint]).as_dict()
    assert record["constraints"] == ["2·chord + -1·span <= 0"]
    assert set(record["spacing"]) == {"min", "mean_nearest"}
    assert record["schema"] == doe.DOE_SCHEMA


def test_integer_parameters_come_back_as_integers():
    integer_space = doe.Space({"n_fins": (3.0, 12.0), "length": (0.1, 1.0)}, integers=("n_fins",))
    design = doe.design(integer_space, 8, method="lhs", seed=0)
    assert all(float(point["n_fins"]).is_integer() for point in design.points)
    assert all(3.0 <= point["n_fins"] <= 12.0 for point in design.points)


# ---------------------------------------------------------------------------------------------- o laço adaptativo
def _evaluate(point: dict[str, float]) -> float:
    return float((point["chord"] * point["span"]) ** 2)


def test_the_adaptive_loop_spends_exactly_the_budget_and_records_every_round(space):
    result = doe.adaptive_design(_evaluate, space, budget=24, initial=8, seed=3)
    assert result["spent"] == 24
    assert len(result["values"]) == 24
    assert sum(entry["added"] for entry in result["trace"]) == 24
    assert result["rounds"] >= 1


def test_the_adaptive_loop_only_proposes_feasible_points(space):
    constraint = doe.LinearConstraint({"chord": 3.0, "span": -1.0}, 0.0)
    result = doe.adaptive_design(_evaluate, space, budget=16, initial=6, seed=1, constraints=[constraint])
    assert all(point["span"] >= 3.0 * point["chord"] for point in result["points"])


def test_a_proposer_that_stalls_falls_back_and_says_so(space):
    class Stalled:
        def propose(self, n, state):
            return [dict(state["points"][0]) for _ in range(n)]      # a mesma proposta sempre

    result = doe.adaptive_design(_evaluate, space, budget=14, initial=6, seed=0, proposer=Stalled())
    assert result["spent"] == 14
    assert any(entry["fallback"] for entry in result["trace"])


def test_a_custom_proposer_receives_the_state_it_needs(space):
    seen = {}

    class Recorder:
        def propose(self, n, state):
            seen.update({"keys": sorted(state), "n": len(state["points"])})
            base = state["points"][0]
            return [{**base, "alpha": float(base["alpha"])} for _ in range(n)]

    doe.adaptive_design(_evaluate, space, budget=8, initial=5, proposer=Recorder())
    assert set(seen["keys"]) >= {"points", "values", "scores", "space"}
    assert seen["n"] >= 5


def test_the_adaptive_loop_validates_its_budget(space):
    with pytest.raises(ValueError):
        doe.adaptive_design(_evaluate, space, budget=0)
