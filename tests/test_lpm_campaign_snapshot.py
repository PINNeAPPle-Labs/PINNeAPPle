"""Invariantes que os cartões de uma campanha em disco têm de satisfazer — checadas em segundos, a cada rodada.

Não são testes de unidade: são o que se pode afirmar sobre **qualquer** cartão bem formado, independentemente de
família, dado e orçamento. Um cartão que viola uma delas está errado sem precisar de opinião — o modelo não pode ser
pior que prever o campo médio, o p90 não pode ser menor que a média, o veredicto da tolerância tem de bater com o
número que ele diz estar usando, e as contagens de divisão têm de somar o dataset.

Rodam contra `~/lpm-campaign` (ou `PINNEAPPLE_LPM_CAMPAIGN`), e pulam quando a campanha não está nesta máquina — é o
mesmo contrato de `tests/test_lpm_boxes.py`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest


def _cartoes() -> list[tuple[str, dict]]:
    raiz = Path(os.environ.get("PINNEAPPLE_LPM_CAMPAIGN") or Path.home() / "lpm-campaign")
    if not raiz.is_dir():
        return []
    saida = []
    for pasta in sorted(p for p in raiz.iterdir() if (p / "model" / "card.json").is_file()):
        saida.append((pasta.name, json.loads((pasta / "model" / "card.json").read_text(encoding="utf-8"))))
    return saida


CARTOES = _cartoes()
if not CARTOES:
    pytest.skip("nenhuma campanha em disco", allow_module_level=True)


@pytest.mark.parametrize("nome,cartao", CARTOES, ids=[n for n, _ in CARTOES])
def test_the_model_beats_the_mean_field(nome, cartao):
    """Um surrogate que não bate o campo médio não é um surrogate: é um erro com pesos."""
    held = cartao["held_out"]
    assert held["relative_l2"] <= held["constant_field_baseline_relative_l2"] + 1e-9, (
        f"{nome}: {held['relative_l2']:.4f} contra baseline {held['constant_field_baseline_relative_l2']:.4f}")


@pytest.mark.parametrize("nome,cartao", CARTOES, ids=[n for n, _ in CARTOES])
def test_the_two_tails_are_both_reported_and_neither_is_negative(nome, cartao):
    """O p90 por desenho **não** tem de ficar acima do erro agrupado — afirmar isso é confundir os dois estimadores.

    A primeira versão deste teste exigia `relative_l2_p90 >= relative_l2` e o `pp_shift_wing` a quebrou com 0,345
    contra 0,347: não é defeito do cartão, é a afirmação que era falsa. O agrupado é `sqrt(Σe²/Σn²)` e o p90 é de
    `e_i/n_i`; numa distribuição de cauda pesada a média pode passar o p90. O que se pode exigir é que os dois estejam
    lá, que sejam finitos e não negativos — e o `pp_airfoil` mostra por que os dois importam: 0,108 e 0,599.
    """
    held = cartao["held_out"]
    assert held.get("relative_l2") is not None and held["relative_l2"] >= 0
    if held.get("relative_l2_p90") is not None:
        assert held["relative_l2_p90"] >= 0
    if held.get("relative_l2_p90_shared_scale") is not None:
        assert held["relative_l2_p90_shared_scale"] >= 0


@pytest.mark.parametrize("nome,cartao", CARTOES, ids=[n for n, _ in CARTOES])
def test_the_tolerance_verdict_matches_the_number_it_says_it_uses(nome, cartao):
    """`within_tolerance` tem de ser a comparação de `relative_l2_within_basis` com `tolerance`, e nada mais.

    É a leitura que o cartão do carro quebrava em silêncio: `within_tolerance: true` ao lado de 0,200 contra 0,17,
    porque o número ao lado não era o número que respondeu. Aqui a igualdade é refeita.
    """
    held = cartao["held_out"]
    if "tolerance_basis" not in held:
        pytest.skip(f"{nome}: cartão anterior ao campo `tolerance_basis`")
    base = held["tolerance_basis"]
    medido = held["relative_l2_within_basis"]
    if medido is None:
        pytest.skip(f"{nome}: cartão sem o número na base do veredicto")
    assert held["within_tolerance"] == (float(medido) <= float(held["tolerance"])), f"{nome}: base {base}"
    escopo = held.get("tolerance_scope") or {}
    if base == "inside_envelope":
        assert escopo.get("relative_l2_inside") == pytest.approx(float(medido))
    else:
        assert float(medido) == pytest.approx(float(held["relative_l2"]))


@pytest.mark.parametrize("nome,cartao", CARTOES, ids=[n for n, _ in CARTOES])
def test_the_split_counts_add_up_to_the_dataset(nome, cartao):
    split, dataset = cartao["split"], cartao["dataset"]
    total = int(dataset["n_designs"])
    treino, held = int(split["n_train_designs"]), int(split["n_holdout_designs"])
    locked = int(split.get("n_locked_designs") or 0)
    assert treino + held <= total, f"{nome}: {treino} + {held} > {total} desenhos"
    assert 0 <= locked <= held, f"{nome}: {locked} travados de {held} de validação"
    # as duas famílias cujo acervo publicado tem validação contam a validação no treino depois do ajuste — a política
    # está no cartão, e o que se exige é que a soma não invente desenhos
    if "validation" in str(split.get("policy", "")).lower() or "publicad" in str(split.get("policy", "")).lower():
        assert treino + held == total, f"{nome}: com divisão publicada a soma tem de fechar o dataset"


@pytest.mark.parametrize("nome,cartao", CARTOES, ids=[n for n, _ in CARTOES])
def test_the_card_says_what_produced_the_number(nome, cartao):
    """Sem ambiente e sem semente não há reprodução — e uma campanha que não se reproduz não é evidência."""
    ambiente = cartao.get("environment") or {}
    if not ambiente:
        pytest.skip(f"{nome}: cartão anterior ao bloco `environment`")
    assert ambiente["python"] and ambiente["torch"] and ambiente["platform"]
    assert cartao["training"]["seed"] is not None
    assert cartao["dataset"]["seed"] is not None
