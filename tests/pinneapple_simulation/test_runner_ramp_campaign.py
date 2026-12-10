"""O experimento das rampas como pipeline: o plano determinístico, e o solver que não finge estar lá (#1643).

O critério do plano é um só, e é o que a issue pede: **dois lados que chamam ``plano()`` com os mesmos argumentos rodam
o mesmo experimento**, e o plano é pequeno e serializável o bastante para ser comparado, citado e versionado. O do
``executar()`` é o oposto: sem solver ele diz o que falta, em vez de devolver sucesso.
"""
from __future__ import annotations

import json

import pytest

from pinneapple_design.geometry.runner_ramp import CASOS, PUBLICADO, TOLERANCIA_MM
from pinneapple_simulation.pipelines.runner_ramp_campaign import (
    REFERENCIA_R0,
    TOLERANCIA_R0,
    casos,
    comparar_referencia,
    digesto,
    executar,
    linhas,
    plano,
)


# ── o plano ───────────────────────────────────────────────────────────────────────────────────────────────
def test_the_plan_is_the_same_dict_on_every_call():
    """O plano é a prova de que dois lados rodam o mesmo experimento: igual byte a byte, ou não é a mesma campanha."""
    assert digesto(plano()) == digesto(plano())
    assert json.dumps(plano(), sort_keys=True) == json.dumps(plano(), sort_keys=True)


def test_the_plan_covers_the_reference_and_the_five_cad_variants():
    p = plano()
    assert p["casos"] == ["R0", *sorted(CASOS)]
    assert p["referencia"] == "R0"


def test_asking_for_a_subset_keeps_the_order_it_was_asked_in():
    assert plano(["V04", "R0"])["casos"] == ["V04", "R0"]


def test_an_unknown_case_is_refused_rather_than_silently_dropped():
    with pytest.raises(ValueError, match="não existem"):
        casos(["V99"])
    with pytest.raises(ValueError, match="duas vezes"):
        casos(["R0", "R0"])


def test_the_reference_has_no_ramp_and_the_variants_do():
    p = plano()
    assert p["geometria"]["R0"]["tipo"] == "canal_sem_rampa"
    for nome in CASOS:
        assert p["geometria"][nome]["tipo"] == "rampa"


def test_the_plan_carries_the_cad_validation_the_variants_were_checked_against():
    """O plano cita o desvio medido, não a promessa de que o CAD está certo."""
    validacao = plano()["validacao_cad"]
    assert validacao["ok"] is True
    assert validacao["tolerancia_mm"] == TOLERANCIA_MM
    assert validacao["pior_desvio_mm"] <= TOLERANCIA_MM
    assert validacao["pior_desvio_mm"] > 0                      # um desvio de zero seria o CAD contra si mesmo


def test_the_eight_lines_are_four_on_the_specification_and_four_near_the_wall():
    rows = linhas()
    assert len(rows) == 8
    assert sum(1 for r in rows if r["grupo"] == "especificacao") == 4
    assert sum(1 for r in rows if r["grupo"] == "parede") == 4
    assert [r["nome"] for r in rows] == ["L0", "L1", "L2", "L3", "P0", "P1", "P2", "P3"]


def test_the_specification_lines_sit_at_the_distance_the_campaign_used():
    for row in linhas():
        if row["grupo"] == "especificacao":
            assert row["s"] == pytest.approx(0.575, abs=0.02)
        else:
            assert row["s"] > 0.575                       # a parede fica a jusante da especificação


def test_the_plan_declares_the_sampling_window_and_its_step():
    janelas = plano(dt_amostragem=0.05, t_fim=3.0)["janelas"]
    assert janelas["dt_amostragem"] == 0.05 and janelas["t_fim"] == 3.0
    assert janelas["fim"] >= janelas["inicio"]


def test_the_plan_is_json_serialisable_without_a_solver():
    texto = json.dumps(plano(), ensure_ascii=False)
    assert json.loads(texto)["schema"] == "pinneapple.runner_ramp_campaign/1"


def test_the_mesh_and_refinement_are_part_of_the_plan_not_of_a_script():
    malha = plano()["malha"]
    assert malha["base"]["tamanho_parede"] < malha["base"]["tamanho_fundo"]
    assert malha["refino"]["remover_internas"] is True
    assert len(malha["refino"]["niveis"]) == len(malha["refino"]["distancia"])


# ── a referência ──────────────────────────────────────────────────────────────────────────────────────────
def test_the_reference_numbers_come_with_their_tolerance():
    assert set(REFERENCIA_R0) == set(TOLERANCIA_R0)
    assert all(valor > 0 for valor in TOLERANCIA_R0.values())


def test_a_run_inside_the_declared_tolerance_reproduces_the_campaign():
    resultado = comparar_referencia(REFERENCIA_R0)
    assert resultado["ok"] and not resultado["fora"] and not resultado["faltando"]


def test_a_run_outside_the_tolerance_is_reported_with_the_gap():
    medido = dict(REFERENCIA_R0)
    medido["k_pico_1"] = REFERENCIA_R0["k_pico_1"] + 3 * TOLERANCIA_R0["k_pico_1"]
    resultado = comparar_referencia(medido)
    assert resultado["ok"] is False and resultado["fora"] == ["k_pico_1"]
    assert resultado["detalhe"]["k_pico_1"]["desvio"] > resultado["detalhe"]["k_pico_1"]["tolerancia"]


def test_a_number_the_run_did_not_measure_is_missing_and_not_passing():
    """Ausente não é dentro da tolerância: é a diferença entre um número e nenhum."""
    medido = {k: v for k, v in REFERENCIA_R0.items() if k != "k_pico_2"}
    resultado = comparar_referencia(medido)
    assert resultado["ok"] is False and resultado["faltando"] == ["k_pico_2"]


# ── o solver ──────────────────────────────────────────────────────────────────────────────────────────────
def test_without_the_solver_the_run_reports_what_is_missing(tmp_path):
    estado = executar(plano(), tmp_path / "run")
    if estado["status"] == "ready":
        pytest.skip("interFoam is installed here, so the missing-solver path cannot be observed")
    assert estado["status"] == "missing_solver"
    assert estado["falta"] == ["interFoam no PATH"]
    assert estado["plano"].startswith("sha256:")
    assert not (tmp_path / "run").exists()          # nada foi escrito como se tivesse rodado


def test_the_plan_still_works_with_no_solver_at_all(tmp_path):
    """O critério da issue: sem OpenFOAM, plano() e o pós-processamento funcionam."""
    p = plano(["R0", "V02"])
    assert p["casos"] == ["R0", "V02"]
    assert comparar_referencia(REFERENCIA_R0)["ok"] is True


def test_an_empty_plan_is_refused_before_anything_runs(tmp_path):
    with pytest.raises(ValueError, match="não tem casos"):
        executar({"casos": []}, tmp_path / "x")


def test_the_cad_heights_are_the_published_ones_within_the_declared_tolerance():
    """O que o plano chama de validado é o CAD contra as alturas publicadas, não uma afirmação."""
    from pinneapple_design.geometry.runner_ramp import validar
    relatorio = validar()
    for nome, (crista, pe) in PUBLICADO.items():
        medido = relatorio["casos"][nome]
        assert abs(medido["altura_crista_mm"] - crista) <= TOLERANCIA_MM, nome
        assert abs(medido["altura_pe_mm"] - pe) <= TOLERANCIA_MM, nome
