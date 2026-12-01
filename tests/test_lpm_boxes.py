"""A caixa declarada contém o acervo? A régua que a família anuncia tem de conter o dado que ela serve.

Este é o teste que a auditoria de 30/11 pediu. O `pp_shift_wing` declarava Reynold de 21,4 a 31,9 milhões para um
acervo de 26,0 a 35,8 e span/mac de 7,987 a 9,666 para um acervo de 5,893 a 9,810: 44 % e 124 % do vão fora da caixa.
Como a caixa declarada é ao mesmo tempo a régua da normalização, a do escore de fora da faixa e a da cobertura, uma
caixa estreita não é um detalhe — ela faz o modelo normalizar 51 dos 81 desenhos para fora de [0, 1], o alarme acusar
corpos que o treino viu, e o relatório publicar uma cobertura que não é a do acervo.

São dois testes, e eles cobrem caminhos diferentes:

- família real com acervo em disco: a caixa tem de conter `specs()`, que é o que o dataset vai gravar;
- cartões de uma campanha em disco: a caixa de cada manifesto tem de conter os desenhos que ele registra — é a mesma
  checagem do `benchmarks.lpm_model_audit`, presa como regressão para que uma caixa encolhida quebre o teste em vez
  de aparecer num relatório que ninguém relê.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from benchmarks.lpm_model_audit import BOX_TOLERANCE, _declared_box  # noqa: E402
from pinneapple_neural.lpm_pipeline import _family_by_name  # noqa: E402

#: as famílias cujo desenho vem de um acervo publicado: a caixa delas tem de conter o acervo, não um sorteio
REAL_DATA = ("pp_shift_wing", "pp_reservoir_opm")


@pytest.mark.parametrize("nome", REAL_DATA)
def test_the_declared_box_of_a_real_data_family_contains_its_own_archive(nome):
    familia = _family_by_name(nome)
    try:
        specs = familia.specs()
    except (FileNotFoundError, KeyError) as exc:
        pytest.skip(f"{nome}: o acervo não está nesta máquina ({exc})")
    if not specs:
        pytest.skip(f"{nome}: a família não publica desenhos")
    for parametro, (lo, hi) in familia.conditioning_params.items():
        valores = [float(spec.operating.get(parametro, spec.geometry.get(parametro))) for spec in specs]
        vao = abs(hi - lo) or 1.0
        assert min(valores) >= lo - BOX_TOLERANCE * vao, (
            f"{nome}: {parametro} vai a {min(valores):.6g}, abaixo do declarado {lo:.6g}")
        assert max(valores) <= hi + BOX_TOLERANCE * vao, (
            f"{nome}: {parametro} vai a {max(valores):.6g}, acima do declarado {hi:.6g}")


def test_every_campaign_card_declares_a_box_that_contains_its_own_manifest():
    raiz = Path(os.environ.get("PINNEAPPLE_LPM_CAMPAIGN") or Path.home() / "lpm-campaign")
    cartoes = sorted(p for p in raiz.iterdir() if (p / "model" / "card.json").is_file()) if raiz.is_dir() else []
    if not cartoes:
        pytest.skip(f"nenhuma campanha em {raiz}")

    import json

    falhas = []
    for pasta in cartoes:
        manifesto = pasta / "dataset" / "manifest.json"
        if not manifesto.is_file():
            continue
        resultado = _declared_box(json.loads(manifesto.read_text(encoding="utf-8")))
        if resultado["ok"] is False:
            falhas.append(f"{pasta.name}: {resultado['detail']}")
    assert not falhas, "\n".join(falhas)
