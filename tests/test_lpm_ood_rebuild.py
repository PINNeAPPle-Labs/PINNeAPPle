"""As divisões da recalibragem do alarme: calibrar na validação e medir no teste, nunca no mesmo conjunto.

O defeito que este arquivo impede é silencioso e caro: tratar "tudo o que não é treino" como um conjunto só faz o
limiar do alarme ser ajustado nos mesmos desenhos em que ele é medido, e o número do cartão sai inflado sem que nada
pareça errado. A asa tem três divisões (treino, validação, teste); o carro só tem duas, e nesse caso a calibração cai
no conjunto medido — o que é aceitável desde que o relatório **declare** isso.
"""
from __future__ import annotations

from benchmarks.lpm_ood_rebuild import _divisoes


def _manifesto(*splits: str) -> list[dict[str, str]]:
    return [{"split": s} for s in splits]


def test_three_splits_are_kept_apart_and_calibration_is_not_the_measure():
    designs = [f"d{i}" for i in range(6)]
    treino, validacao, teste, compartilhado = _divisoes(designs, _manifesto("train", "train", "validation", "test",
                                                                           "test", "train"))
    assert treino == ["d0", "d1", "d5"]
    assert validacao == ["d2"]
    assert teste == ["d3", "d4"]
    assert compartilhado is False, "com validação separada, o número medido é limpo"


def test_validation_is_never_folded_into_the_measured_set_when_a_test_split_exists():
    """O erro que já aconteceu: 14 de validação + 14 de teste viram 28 e o alarme parece acusar um número maior."""
    designs = [f"d{i}" for i in range(5)]
    _, validacao, teste, _ = _divisoes(designs, _manifesto("train", "train", "validation", "test", "validation"))
    assert set(validacao).isdisjoint(teste), "o que calibra não pode estar no que mede"
    assert len(teste) == 1 and len(validacao) == 2


def test_without_validation_the_calibration_falls_back_to_the_measured_set_and_says_so():
    designs = [f"d{i}" for i in range(3)]
    treino, validacao, teste, compartilhado = _divisoes(designs, _manifesto("train", "test", "test"))
    assert treino == ["d0"] and teste == ["d1", "d2"]
    assert validacao == teste
    assert compartilhado is True, "sem validação, o cartão tem de declarar que calibrou no que mediu"


def test_a_manifest_with_a_single_split_still_does_not_crash():
    _, validacao, teste, compartilhado = _divisoes(["d0", "d1"], _manifesto("train", "train"))
    assert validacao == [] and teste == []
    assert compartilhado is True
