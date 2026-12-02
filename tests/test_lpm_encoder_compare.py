"""O critério da tela de representações: uma diferença menor que o desvio entre sementes não é uma diferença.

A tela comparou quatro representações de geometria com **uma** semente e publicou uma ordem entre números que estavam a
2,5 % um do outro — sem saber se 2,5 % era a representação ou a inicialização. O `docs/campaign/protocolo-2027.md`
travou a regra ("com três sementes, e uma diferença menor que o desvio entre elas não é uma diferença"), e estes testes
fixam a aritmética dela: com uma semente não se afirma nada; com três, o veredicto é a diferença contra o maior dos dois
desvios, e o resumo diz quantos pares a tela consegue de fato ordenar.
"""
from __future__ import annotations

import pytest

from benchmarks.lpm_encoder_compare import criterion


def _linha(valor: float, sd: float | None = None) -> dict[str, object]:
    return {"held_out_relative_l2": valor, "replicates_sd": sd}


def test_one_seed_is_a_number_without_a_bar_and_the_criterion_says_so():
    """Com uma semente o desvio não foi medido: nenhuma diferença é afirmável, e o veredicto é `None`, não `False`.

    A distinção importa — `False` diria "medi e deu dentro do ruído", que é uma afirmação mais forte do que a evidência
    disponível. `None` é a resposta honesta de quem não tem a barra.
    """
    veredicto = criterion({"deepsets": _linha(0.198), "spectral": _linha(0.203)})
    assert veredicto["separable"] == 0
    assert veredicto["compared"] == 0
    par = veredicto["pairs"][0]
    assert par["separable"] is None and par["threshold"] is None
    assert "uma semente" in veredicto["reading"]


def test_a_difference_below_the_between_seed_deviation_is_not_a_difference():
    """2,5 % de diferença com 0,02 de desvio entre sementes é ruído de inicialização, não representação.

    É o caso do `pp_fin`: 0,198 contra 0,203, e as quatro candidatas empatavam dentro de 4 %. O critério tem de recusar
    a ordenação, e não apenas avisar que ela é frágil.
    """
    veredicto = criterion({"deepsets": _linha(0.198, 0.020), "spectral": _linha(0.203, 0.018),
                           "graph": _linha(0.205, 0.022), "profile": _linha(0.206, 0.019)})
    assert [p["separable"] for p in veredicto["pairs"]] == [False, False, False]
    assert veredicto["separable"] == 0 and veredicto["compared"] == 3
    assert "empatam" in veredicto["reading"]
    assert veredicto["pairs"][0]["threshold"] == pytest.approx(0.020)      # o **maior** dos dois desvios


def test_a_difference_past_the_bar_is_reported_as_one_and_the_others_are_not():
    """Uma candidata que difere além do ruído aparece com nome; as que não diferem continuam caladas."""
    veredicto = criterion({"deepsets": _linha(0.300, 0.010), "spectral": _linha(0.500, 0.012),
                           "graph": _linha(0.305, 0.010)})
    separaveis = {p["against"]: p["separable"] for p in veredicto["pairs"]}
    assert separaveis == {"spectral": True, "graph": False}
    assert "spectral" in veredicto["reading"] and "graph" not in veredicto["reading"]
    assert veredicto["separable"] == 1 and veredicto["compared"] == 2


def test_without_the_production_representation_there_is_nothing_to_compare_against():
    """A ordem da tela é sempre "alguma bate a que está em produção": sem ela, o critério não inventa um ranking."""
    veredicto = criterion({"deepsets": {"error": "RuntimeError: boom"}, "profile": _linha(0.206, 0.01)})
    assert veredicto["pairs"] == [] and veredicto["compared"] == 0
    assert "deepsets" in veredicto["note"]


def test_an_encoder_that_failed_does_not_become_a_comparison():
    """Uma representação que estourou no meio do treino não entra no critério como se tivesse medido."""
    veredicto = criterion({"deepsets": _linha(0.198, 0.010), "profile": {"error": "RuntimeError: 37x64"}})
    assert veredicto["pairs"] == [] and veredicto["compared"] == 0
