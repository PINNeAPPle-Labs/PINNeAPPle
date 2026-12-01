"""A auditoria dos modelos: as nove checagens e o defeito que cada uma pega.

Um teste que só confirma que o acervo atual passa não prova que a checagem funciona — prova que hoje está tudo bem. O
que estes testes fazem é **quebrar de propósito**, uma coisa de cada vez, e exigir que a checagem certa seja a que
acusa: o cartão que conta a validação como treino, o corpo dos dois lados da divisão, a caixa que não contém o dado, a
nuvem de pontos compartilhada por corpos diferentes e o cartão sem tolerância.
"""
from __future__ import annotations

import copy

import pytest

torch = pytest.importorskip("torch")

from benchmarks.lpm_model_audit import checks  # noqa: E402
from pinneapple_neural.lpm_stages.fit import _split_by_geometry  # noqa: E402

N_CORPOS = 6
POR_CORPO = 2
SEMENTE = 0


def _manifesto(com_descritor: bool = True) -> dict:
    """Seis corpos, dois desenhos cada, com a geometria viajando no condicionamento."""
    designs = []
    for corpo in range(N_CORPOS):
        for condicao in range(POR_CORPO):
            designs.append({
                "label": f"corpo{corpo}:c{condicao}",
                "geometry_id": corpo,
                "split": "",
                "geometry": {"length_m": 0.5 + 0.15 * corpo, "thickness": 0.01 + 0.005 * corpo},
                "operating": {"alpha_deg": -4.0 + 2.0 * condicao + corpo},
            })
    familia = {"name": "família_de_teste_sem_registro", "operating_params": {"alpha_deg": [-4.0, 20.0]},
               "geometry_features": {"thickness": [0.01, 0.05]} if com_descritor else {}}
    return {"family": familia, "designs": designs}


def _cartao(manifesto: dict, **mudancas) -> dict:
    treino, teste = _split_by_geometry(manifesto, 0.34, SEMENTE)
    cartao = {
        "family": {"name": manifesto["family"]["name"]},
        "dataset": {"seed": SEMENTE, "refined_geometries": []},
        "split": {"policy": "random by geometry, fixed by the seed", "seed": SEMENTE, "holdout_fraction": 0.34,
                  "n_train_designs": len(treino), "n_holdout_designs": len(teste), "n_locked_designs": 0},
        "training": {"seed": SEMENTE},
        "held_out": {"relative_l2": 0.08, "tolerance": 0.15, "within_tolerance": True,
                     "constant_field_baseline_relative_l2": 0.9, "tolerance_basis": "inside_envelope"},
    }
    for caminho, valor in mudancas.items():
        alvo = cartao
        partes = caminho.split(".")
        for parte in partes[:-1]:
            alvo = alvo[parte]
        alvo[partes[-1]] = valor
    return cartao


def _desenhos(pontos_iguais: bool) -> list:
    """Os desenhos como o dataset os entrega: ``params`` normalizado, ``points`` na nuvem do corpo."""
    desenhos = []
    for corpo in range(N_CORPOS):
        for condicao in range(POR_CORPO):
            base = torch.linspace(0.0, 1.0, 8).reshape(-1, 1)
            pontos = base.repeat(1, 2) if pontos_iguais else base.repeat(1, 2) * (1.0 + 0.1 * corpo)
            desenhos.append(type("D", (), {
                "points": pontos,
                "params": torch.tensor([(-4.0 + 2.0 * condicao + corpo + 4.0) / 24.0,
                                        (0.01 + 0.005 * corpo) / 0.04]),
            })())
    return desenhos


def _registrar_familia(monkeypatch) -> None:
    """Registra uma família de teste cujo split é o publicado pelo manifesto — o caminho das famílias de dado real."""
    import pinneapple_neural.lpm_pipeline as pipeline
    from pinneapple_neural.lpm_pipeline import FieldFamily

    class _Publicada(FieldFamily):
        name = "família_de_teste_sem_registro"

    monkeypatch.setattr(pipeline, "_family_by_name", lambda nome: _Publicada())


def test_a_coherent_card_passes_every_check():
    manifesto = _manifesto()
    resultado = checks(_cartao(manifesto), manifesto, _desenhos(pontos_iguais=False))
    falhas = {nome: entrada["detail"] for nome, entrada in resultado.items() if entrada["ok"] is False}
    assert not falhas, falhas
    assert set(resultado) == {"split", "reproducible", "declared_box", "seeds", "normalization", "grouping",
                              "blind_geometry", "leakage", "record"}


def test_a_card_that_counts_the_validation_split_as_training_fails_reproducible():
    """É o defeito real do `pp_shift_wing` e do `pp_reservoir_opm`: o cartão soma validação ao treino.

    Ali é de propósito e a família declara a política; aqui o cartão diz um número que a regra declarada não reproduz,
    que é o que o teste tem de pegar.
    """
    manifesto = _manifesto()
    cartao = _cartao(manifesto)
    cartao["split"]["n_train_designs"] += POR_CORPO
    resultado = checks(cartao, manifesto, _desenhos(pontos_iguais=False))
    assert resultado["reproducible"]["ok"] is False
    assert "refeito" in resultado["reproducible"]["detail"]


def test_a_body_on_both_sides_of_the_split_fails_the_split_and_the_grouping(monkeypatch):
    """Um corpo dos dois lados é vazamento — e a reconstrução por corpo é o que o detecta.

    Para exercitar o caminho do split publicado (o das famílias de dado real) a família é registrada aqui: sem ela a
    auditoria cai na regra da semente, que nunca põe um corpo dos dois lados por construção.
    """
    manifesto = _manifesto()
    cartao = _cartao(manifesto)
    treino, teste = _split_by_geometry(manifesto, 0.34, SEMENTE)
    corpo_teste = manifesto["designs"][teste[0]]["geometry_id"]
    visto = 0
    for record in manifesto["designs"]:
        if record["geometry_id"] != corpo_teste:
            record["split"] = "train"
            continue
        # o mesmo corpo dos dois lados: a primeira condição treina e a segunda é avaliada — é o vazamento que um
        # split por desenho produz e que a divisão por corpo existe para impedir
        record["split"] = "train" if visto == 0 else "test"
        visto += 1
    _registrar_familia(monkeypatch)
    resultado = checks(cartao, manifesto, _desenhos(pontos_iguais=False))
    assert resultado["split"]["ok"] is False
    assert "corpos em comum" in resultado["split"]["detail"]
    assert resultado["grouping"]["ok"] is False


def test_a_declared_box_that_does_not_contain_the_data_fails_declared_box():
    """A caixa do `pp_shift_wing` antes de 30/11: Reynold declarado até 31,9 milhões para um acervo até 35,8."""
    manifesto = _manifesto()
    manifesto["family"]["operating_params"]["alpha_deg"] = [-4.0, 0.0]
    resultado = checks(_cartao(manifesto), manifesto, _desenhos(pontos_iguais=False))
    assert resultado["declared_box"]["ok"] is False
    assert "alpha_deg" in resultado["declared_box"]["detail"]


def test_a_shared_mesh_without_body_descriptors_fails_blind_geometry():
    """O carro até 30/11: a mesma nuvem para todos os corpos e nenhum descritor no condicionamento."""
    manifesto = _manifesto(com_descritor=False)
    resultado = checks(_cartao(manifesto), manifesto, _desenhos(pontos_iguais=True))
    assert resultado["blind_geometry"]["ok"] is False
    assert "idêntica" in resultado["blind_geometry"]["detail"]


def test_a_shared_mesh_with_a_descriptor_is_not_blind():
    """A nuvem compartilhada não é defeito quando o corpo chega por outro caminho — é o caso de um acervo de malha fixa
    com a forma no condicionamento."""
    manifesto = _manifesto(com_descritor=True)
    resultado = checks(_cartao(manifesto), manifesto, _desenhos(pontos_iguais=True))
    assert resultado["blind_geometry"]["ok"] is True


def test_a_card_without_a_tolerance_or_a_baseline_fails_the_record():
    manifesto = _manifesto()
    cartao = _cartao(manifesto)
    cartao["held_out"] = {"relative_l2": 0.08}
    resultado = checks(cartao, manifesto, _desenhos(pontos_iguais=False))
    assert resultado["record"]["ok"] is False


def test_a_conditioning_value_outside_the_unit_box_fails_normalization():
    manifesto = _manifesto()
    desenhos = copy.copy(_desenhos(pontos_iguais=False))
    desenhos[0] = type("D", (), {"points": desenhos[0].points, "params": torch.tensor([1.4, 0.5])})()
    resultado = checks(_cartao(manifesto), manifesto, desenhos)
    assert resultado["normalization"]["ok"] is False


def test_without_a_dataset_the_checks_that_need_one_say_so_instead_of_passing():
    """``None`` não é ``True``: uma checagem que não pôde ser feita não pode aparecer como aprovada."""
    manifesto = _manifesto(com_descritor=False)
    resultado = checks(_cartao(manifesto), manifesto, None)
    assert resultado["normalization"]["ok"] is None
    assert resultado["blind_geometry"]["ok"] is None
