"""A fila como dado: cada item com lugar, motivo, custo e critério — e o documento sai dela.

O que este arquivo protege é o que faz uma fila ser útil em vez de uma lista de vontades: **ordem sem buraco**,
**dependência que existe** e **critério de pronto escrito**. Um item sem "sai da fila quando" é um item que ninguém
sabe quando terminou; é o tipo de linha que fica anos na lista.
"""
from __future__ import annotations

import re

import pytest

from benchmarks import lpm_fila as F


def test_every_item_carries_the_four_things_a_queue_needs():
    for item in F.FILA:
        assert item.titulo and item.o_que and item.porque_aqui and item.quanto and item.pronto_quando, item.id
        assert len(item.porque_aqui) > 40, f"{item.id}: o motivo tem de dizer o que destrava, não que é importante"
        assert item.estado in ("rodando", "espera", "feito", "decisao"), item.id


def test_the_order_has_no_gaps_and_the_dependencies_point_at_real_items():
    numeros = [i.n for i in F.FILA]
    assert numeros == list(range(len(F.FILA))), numeros
    validos = set(numeros)
    for item in F.FILA:
        if item.depende:
            assert int(item.depende) in validos, f"{item.id} depende de {item.depende}, que não existe"
            assert int(item.depende) < item.n, f"{item.id} depende do futuro ({item.depende})"


def test_what_is_done_is_marked_done_and_carries_the_measured_number():
    """Um item "feito" sem o número medido é um item que ninguém consegue conferir depois."""
    feitos = F.por_estado("feito")
    assert feitos, "a asa já foi treinada e o alarme já foi religado"
    for item in feitos:
        assert re.search(r"\d", item.porque_aqui), f"{item.id}: feito sem número medido"
        assert item.pronto_quando, item.id


def test_the_only_running_item_is_the_head_of_the_queue():
    """Pode não haver nenhum rodando; o que não pode é haver um rodando com item esperando à frente dele.

    O item que roda é o primeiro da fila que ainda depende da máquina — o que está atrás dele já saiu (feito) ou não
    sai por máquina (decisão). Antes esta regra era "o rodando é o item 0"; ela deixou de valer quando os primeiros
    itens foram fechados e a fila passou a rodar mais adiante.
    """
    rodando = F.por_estado("rodando")
    assert len(rodando) <= 1
    for item in rodando:
        adiante = [i for i in F.FILA if i.n < item.n and i.estado == "espera"]
        assert not adiante, f"{item.id} roda com {[i.id for i in adiante]} esperando à frente"


def test_the_four_pipelines_are_declared_with_their_state_today():
    assert len(F.PIPELINES) == 4
    nomes = " ".join(p["nome"] for p in F.PIPELINES)
    for solver in ("OpenFOAM", "CalculiX", "Elmer", "OPM"):
        assert solver in nomes, solver
    for p in F.PIPELINES:
        assert p["para"] and p["hoje"] and p["tempo"], p["nome"]


def test_the_document_and_the_pdf_rows_come_from_the_same_list():
    texto = F.markdown()
    for item in F.FILA:
        assert item.titulo in texto, item.id
    linhas = F.linhas()
    assert len(linhas) == len(F.FILA)
    assert {linha["n"] for linha in linhas} == {str(i.n) for i in F.FILA}


def test_the_summary_counts_match_the_list():
    r = F.resumo()
    assert r["n"] == len(F.FILA)
    assert r["feitos"] + r["rodando"] + r["esperando"] + r["decisao"] == r["n"]
    assert r["horas_estimadas_no_topo"] > 0, "a fila tem horas de máquina declaradas"


def test_an_item_without_a_reason_is_not_acceptable():
    """O construtor da fila é burro de propósito; o que impede a linha vazia é este teste."""
    with pytest.raises(TypeError):
        F.Item(99, "x", "t")           # faltam os campos obrigatórios
