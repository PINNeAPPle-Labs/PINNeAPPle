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
    assert AhmedBody.tolerance == 0.14
    nota = AhmedBody.tolerance_note
    assert "0,1335" in nota and "envelope" in nota and "60 m/s" in nota   # o número medido, e a fronteira
    assert "0,17" in nota and "defeito de representação" in nota          # o padrão anterior, e por que caiu


def test_the_car_card_carries_the_note_and_the_machine_readable_licence_flag():
    descrito = AhmedBody().describe()
    assert descrito["tolerance"] == 0.14 and descrito["tolerance_note"].startswith("decidido em 30/11/2026")
    assert descrito["reference"]["non_commercial"] is False              # o acervo do carro é cc-by-4.0


def test_the_car_conditioning_carries_the_body_and_not_only_the_speed():
    """A malha da campanha é uma só: sem os descritores, o modelo recebe o mesmo corpo 44 vezes.

    Foi o que manteve o erro em 0,20 enquanto 1.200 épocas e três sementes não moviam nada. Estes dois números são o
    corpo, e é o condicionamento que os leva até a rede.
    """
    from pinneapple_neural.lpm_pipeline import DesignSpec

    corpo = DesignSpec(geometry={"slant_deg": 30.0, "clearance_mm": 50.0}, operating={"speed_ms": 60.0},
                       geometry_id=0, label="pp_car:corpo", split="test")
    valores = AhmedBody().conditioning(corpo)
    assert set(valores) == {"speed_ms", "slant_deg", "clearance_mm"}
    assert valores["slant_deg"] == 30.0 and valores["clearance_mm"] == 50.0


# ----------------------------------------------------------------------------------------------------------------
# O registro: qual número responde pela tolerância, dito no cartão em vez de inferido por quem lê.
# ----------------------------------------------------------------------------------------------------------------

def test_the_record_names_the_number_the_verdict_is_about():
    """O cartão do carro dizia `within_tolerance: true` ao lado de 0,200 e tolerância 0,17 — e estava certo.

    O veredicto é sobre os 0,166 dos seis corpos dentro do envelope; o 0,200 é o agregado, que mistura os quatro que
    extrapolam. O que faltava era o registro dizer qual é qual — e é isso que este teste fixa, com os números do
    cartão real.
    """
    from pinneapple_neural.lpm_stages.fit import tolerance_record

    cartao_do_carro = {"relative_l2": 0.20039, "tolerance_scope": {"relative_l2_inside": 0.16577,
                                                                  "relative_l2_outside": 0.24293,
                                                                  "n_inside": 6, "n_outside": 4}}
    registro = tolerance_record(cartao_do_carro, 0.17)
    assert registro["tolerance_basis"] == "inside_envelope"
    assert registro["relative_l2_within_basis"] == 0.16577
    assert registro["within_tolerance"] is True            # dentro do envelope, que é o que a tolerância promete
    assert registro["within_tolerance_aggregate"] is False  # o agregado não, e o cartão não pode fingir que sim


def test_without_a_scope_the_two_verdicts_are_the_same_and_the_basis_says_so():
    from pinneapple_neural.lpm_stages.fit import tolerance_record

    registro = tolerance_record({"relative_l2": 0.04}, 0.05)
    assert registro["tolerance_basis"] == "aggregate"
    assert registro["relative_l2_within_basis"] == 0.04
    assert registro["within_tolerance"] is True and registro["within_tolerance_aggregate"] is True

    reprovado = tolerance_record({"relative_l2": 0.09}, 0.05)
    assert reprovado["within_tolerance"] is False and reprovado["within_tolerance_aggregate"] is False


def test_a_scope_without_an_inside_number_falls_back_to_the_aggregate_instead_of_inventing_one():
    """Um escopo que só tem os de fora não pode virar "passou": sem número de dentro, quem responde é o agregado."""
    from pinneapple_neural.lpm_stages.fit import tolerance_record

    registro = tolerance_record({"relative_l2": 0.30, "tolerance_scope": {"relative_l2_inside": None,
                                                                         "relative_l2_outside": 0.30,
                                                                         "n_inside": 0, "n_outside": 3}}, 0.05)
    assert registro["tolerance_basis"] == "aggregate"
    assert registro["within_tolerance"] is False

