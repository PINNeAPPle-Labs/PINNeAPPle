"""A tolerância responde pelo que está dentro do envelope de treino; fora dele o número é extrapolação.

O carro foi o caso que mostrou isso: quatro dos dez corpos de teste estão a 60 m/s, acima de tudo o que o treino
cobriu, e o agregado misturava o erro de interpolação (que a tolerância promete) com o de extrapolação (que é outra
afirmação). Estes testes fixam a separação sem treinar nada: a regra é aritmética sobre o que foi medido.
"""
from __future__ import annotations

import math

from pinneapple_neural.lpm_families_industry import AhmedBody
from pinneapple_neural.lpm_stages.fit import _tolerance_scope


def test_nothing_outside_the_envelope_means_no_scope_block():
    """Quando todo o teste está dentro, o agregado já é o número e o cartão não ganha um bloco para dizer o óbvio."""
    assert _tolerance_scope([(True, 0.2, 10.0), (True, 0.3, 10.0)]) is None
    assert _tolerance_scope([]) is None


def test_the_scope_splits_the_two_errors_and_weights_them_like_the_family_metric():
    rows = [(True, 3.0, 10.0), (True, 0.0, 10.0),      # dentro: erro ponderado sqrt(9/200) = 0,2121
            (False, 8.0, 10.0)]                          # fora: 8/10 = 0,8
    escopo = _tolerance_scope(rows)
    assert escopo["n_inside"] == 2 and escopo["n_outside"] == 1
    assert escopo["relative_l2_inside"] == math.sqrt(9.0 / 200.0)      # norma-ponderado, não média simples
    assert escopo["relative_l2_outside"] == 0.8
    assert "extrapolação" in escopo["note"]


def test_the_car_declares_a_standard_it_actually_meets_and_says_where_it_was_measured():
    assert AhmedBody.tolerance == 0.17
    nota = AhmedBody.tolerance_note
    assert "0,166" in nota and "envelope" in nota and "60 m/s" in nota   # o número medido, e a fronteira
    assert "0,15" in nota                                                # o padrão antigo, e por que caiu


def test_the_car_card_carries_the_note_and_the_machine_readable_licence_flag():
    descrito = AhmedBody().describe()
    assert descrito["tolerance"] == 0.17 and descrito["tolerance_note"].startswith("decidido em 30/11/2026")
    assert descrito["reference"]["non_commercial"] is False              # o acervo do carro é cc-by-4.0
