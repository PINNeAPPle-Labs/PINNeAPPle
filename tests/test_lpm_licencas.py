"""O que se publica de um modelo ajustado sobre um acervo de uso não comercial.

A decisão de 30/11/2026 é: números sim, pesos não. O que estes testes protegem é que ela seja **executável** — um
cartão que a declare e uma função que recuse o resto — em vez de uma frase que a próxima pessoa reescreve sem notar.
"""
from __future__ import annotations

import pytest

from pinneapple_neural import _licencas
from pinneapple_neural.lpm_shift_wing import ShiftWing


def test_the_wing_corpus_is_marked_non_commercial_by_a_field_and_not_by_reading_the_text():
    assert ShiftWing.reference.non_commercial is True
    assert "NC" in ShiftWing.reference.licence            # o texto continua lá, citado
    assert ShiftWing.reference.as_dict()["non_commercial"] is True


def test_numbers_cards_and_figures_are_publishable_and_weights_and_data_are_not():
    allowed = _licencas.politica_de_publicacao(non_commercial=True)
    assert allowed["numbers"] and allowed["cards"] and allowed["figures"]
    assert not allowed["weights"] and not allowed["dataset"]


def test_a_commercial_corpus_blocks_nothing():
    assert all(_licencas.politica_de_publicacao(non_commercial=False).values())


def test_the_guard_refuses_weights_of_a_non_commercial_model_and_names_the_licence():
    _licencas.require_publishable(True, "numbers")        # não levanta
    with pytest.raises(_licencas.LicenceError) as erro:
        _licencas.require_publishable(True, "weights", what="pp_shift_wing")
    assert "CC-BY-NC-4.0" in str(erro.value) and "pp_shift_wing" in str(erro.value)
    _licencas.require_publishable(False, "weights")       # acervo livre: passa


def test_an_artefact_nobody_classified_is_refused_rather_than_assumed_publishable():
    """Errar para o lado de não publicar é o lado certo quando a licença é restritiva."""
    assert not _licencas.pode_publicar(True, "torchscript-traced-model")
    with pytest.raises(_licencas.LicenceError):
        _licencas.require_publishable(True, "torchscript-traced-model")
