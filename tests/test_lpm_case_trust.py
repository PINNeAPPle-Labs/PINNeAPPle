"""A aquisição ligada à confiança do modelo: onde o LPM está menos seguro é onde a próxima simulação paga.

O que os testes cobram é o que separa uma aquisição de um sorteio: o ponto proposto é o de **menor confiança**
segundo a calibração de ``lpm_stages.trust``, a confiança vem da tabela e não de um número inventado, a rodada
registra o que foi medido, e um ponto que o modelo não consegue avaliar é recusado e contado — não engolido.
"""
from __future__ import annotations

import math

import pytest

from pinneapple_neural.lpm_case import doe
from pinneapple_neural.lpm_stages import trust


@pytest.fixture()
def space() -> doe.Space:
    return doe.Space({"x": (0.0, 1.0), "y": (0.0, 1.0)})


def _distance_to(centre: tuple[float, float], scale: float = 0.1):
    """Um escore cru com a forma do ``ood_score``: 0 no centro conhecido, crescendo fora dele."""

    def score(point: dict[str, float]) -> float:
        return math.hypot(point["x"] - centre[0], point["y"] - centre[1]) / scale

    return score


def test_without_a_calibration_the_confidence_decays_in_the_raw_score(space):
    proposer = doe.TrustProposer(score=_distance_to((0.2, 0.2)))
    assert proposer.calibrated is False
    assert proposer.confidence({"x": 0.2, "y": 0.2}) == pytest.approx(1.0, abs=1e-3)
    near, far = proposer.confidence({"x": 0.3, "y": 0.2}), proposer.confidence({"x": 1.0, "y": 1.0})
    assert 1.0 > near > far > 0.0


def test_the_calibration_comes_from_the_trust_knots():
    score = _distance_to((0.2, 0.2))
    calibration = trust.calibrate_from_scores([score({"x": 0.2 + 0.01 * i, "y": 0.2}) for i in range(20)])
    proposer = doe.TrustProposer(score=score, calibration=calibration)
    assert proposer.calibrated is True
    inside = proposer.confidence({"x": 0.2, "y": 0.2})
    outside = proposer.confidence({"x": 0.95, "y": 0.95})
    assert inside > 0.9 and outside < 0.2
    assert 0.0 <= outside < inside <= 1.0


def test_the_proposal_lands_where_the_model_is_least_confident(space):
    score = _distance_to((0.2, 0.2))
    proposer = doe.TrustProposer(score=score, calibration=(
        trust.calibrate_from_scores([score({"x": 0.2 + 0.01 * i, "y": 0.2}) for i in range(20)])), candidates=64)
    result = doe.adaptive_design(lambda point: float(point["x"] + point["y"]), space, budget=16, initial=6,
                                 seed=3, proposer=proposer, batch=2)
    assert result["spent"] == 16
    proposed = [point for entry in result["trace"][1:] for point in entry["points"]]
    assert proposed
    distances = [math.hypot(point["x"] - 0.2, point["y"] - 0.2) for point in proposed]
    assert min(distances) > 0.4                     # longe do centro confiável, e não um passo de cada vez


def test_each_round_records_what_the_acquisition_measured(space):
    """Sem o registro da confiança por rodada, uma rodada adaptativa não se distingue de um sorteio."""
    proposer = doe.TrustProposer(score=_distance_to((0.5, 0.5)), candidates=32)
    result = doe.adaptive_design(lambda point: float(point["x"]), space, budget=8, initial=4, seed=1,
                                 proposer=proposer, batch=2)
    rounds = result["trace"][1:]
    assert rounds
    for entry in rounds:
        assert "acquisition" in entry and "acquisition_refused" in entry
        for record in entry["acquisition"]:
            assert 0.0 <= record["confidence"] <= 1.0
            assert record["raw"] >= 0.0
            assert set(record["point"]) == {"x", "y"}


def test_a_point_the_model_cannot_score_is_refused_and_counted(space):
    """O escore que levanta não vira proposta: a aquisição que engole a exceção propõe o que não sabe medir."""
    calls = {"n": 0}

    def fragile(point: dict[str, float]) -> float:
        calls["n"] += 1
        if calls["n"] % 2:
            raise RuntimeError("o modelo não carrega esta geometria")
        return 1.0

    proposer = doe.TrustProposer(score=fragile, candidates=16)
    proposals = proposer.propose(4, {"points": [{"x": 0.5, "y": 0.5}], "space": space, "seed": 0, "round": 1,
                                     "values": [0.0], "scores": [0.0]})
    assert proposer.refused == 8
    assert 0 < len(proposals) <= 4
    assert all(set(point) == {"x", "y"} for point in proposals)


def test_a_proposer_that_cannot_propose_nothing_leaves_the_loop_to_fall_back(space):
    def broken(point: dict[str, float]) -> float:
        raise RuntimeError("sem modelo")

    proposer = doe.TrustProposer(score=broken, candidates=8)
    result = doe.adaptive_design(lambda point: float(point["x"]), space, budget=6, initial=4, seed=2,
                                 proposer=proposer, batch=2)
    assert result["spent"] == 6                     # o orçamento é cumprido mesmo com a aquisição quebrada
    assert any(entry["fallback"] for entry in result["trace"])
    assert result["trace"][-1]["acquisition_refused"] > 0


class _FakeModel:
    """O mínimo do ``LargePhysicsModel`` que a aquisição usa: ``ood(design)`` com o escore cru."""

    def __init__(self, known: list[float]) -> None:
        self.known = known
        self.calls = 0

    def ood(self, design: dict[str, float]) -> dict[str, float]:
        self.calls += 1
        return {"ood_score": abs(float(design["x"]) - 0.25) / 0.05}


def test_from_model_measuring_the_training_designs_once(space):
    """A calibração sai dos desenhos que o modelo já conhece, e cada ponto novo custa uma medida só."""
    model = _FakeModel([0.1, 0.2, 0.3])
    proposer = doe.TrustProposer.from_model(model, lambda point: point, designs=[{"x": 0.2 + 0.01 * i} for i in range(6)])
    assert proposer.calibrated is True
    after_fit = model.calls
    assert after_fit == 6                           # uma passada pelos desenhos de treino, não duas
    confidence = proposer.confidence({"x": 0.25})
    assert model.calls == after_fit + 1
    assert confidence > proposer.confidence({"x": 1.0})
