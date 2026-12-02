"""O roadmap em forma de dado: 68 famílias, cada uma com solver, e nenhuma sem os cinco estágios.

O que este arquivo protege é a regra que o dono da campanha escreveu: **todo pipeline tem geração e validação de
geometria e malha, simulação, geração de dados, treino e validação** — e o solver de cada família está nomeado, porque
um catálogo de famílias sem o solver ao lado é uma lista de desejos.
"""
from __future__ import annotations

import pytest

from pinneapple_neural.lpm_fidelity import VERDICTS
from pinneapple_neural.lpm_roadmap import FAMILIES, STAGES, by_name, stages, summary

REQUIRED = ("main", "alt", "inputs", "outputs", "cost", "complexity", "phase", "priority", "ours")


def test_the_roadmap_has_the_sixty_eight_families_of_the_reference():
    assert len(FAMILIES) == 68
    assert len(STAGES) == 5


def test_every_family_names_its_solver_and_what_it_takes_and_gives():
    for name, entry in FAMILIES.items():
        for field in REQUIRED:
            assert field in entry, f"{name} não declara {field}"
        assert entry["main"], f"{name}: sem simulador principal não há campo"
        assert entry["inputs"] and entry["outputs"], f"{name}: entradas e saídas são o contrato da família"
        assert entry["cost"] and entry["complexity"]
        assert entry["phase"] in (0, 1, 2, 3, 4) and entry["priority"] in ("P0", "P1", "P2")


def test_every_family_has_the_five_stages_and_the_first_is_geometry_and_mesh_validation():
    for name in FAMILIES:
        found = stages(name)
        assert [s["stage"] for s in found] == [s[0] for s in STAGES], name
        assert "geometria" in found[0]["stage"] and "malha" in found[0]["stage"]
        assert "validad" in found[0]["does"], f"{name}: o estágio 1 tem de gerar **e validar**"
        assert found[1]["does"], f"{name}: o estágio 2 nomeia o solver"
        assert "held-out" in found[4]["does"] or "held-out" in found[4]["rule"], name


def test_the_mapping_points_at_families_that_exist():
    """Onde o roadmap diz que a família já é nossa, o nome tem de existir no catálogo."""
    for name, entry in FAMILIES.items():
        if entry["ours"]:
            assert entry["ours"] in VERDICTS, f"{name}: mapeia para {entry['ours']}, que não está no catálogo"


def test_the_summary_says_how_many_are_ready_and_how_many_are_work():
    data = summary()
    assert data["n_families"] == 68
    assert data["n_mapped"] + data["n_new"] == 68
    assert data["mapped_to_a_missing_family"] == []
    assert sum(data["by_phase"].values()) == 68
    assert "OpenFOAM" in data["solvers"]


def test_an_unknown_family_is_named_with_the_list_of_the_known_ones():
    with pytest.raises(KeyError) as erro:
        by_name("pp_inexistente")
    assert "wind_farm" in str(erro.value)


def test_the_queue_carries_the_roadmap_after_the_current_jobs(tmp_path):
    """A fila de hoje não muda de ordem; o roadmap entra **depois** dela, como trabalho a fazer."""
    from benchmarks import lpm_queue

    planned = lpm_queue.plan(tmp_path, scale="smoke", validation=True)
    assert planned["jobs"], "a fila atual não pode esvaziar"
    items = planned["roadmap"]
    assert len(items) == 68
    assert {item["state"] for item in items} <= {"pronta", "converter", "criar"}
    # as fases vêm antes da prioridade, e P0 antes de P1 dentro da fase
    ordem = [(item["phase"], {"P0": 0, "P1": 1, "P2": 2}[item["priority"]]) for item in items]
    assert ordem == sorted(ordem)
    # e o item que já está pronto é o que a fila de hoje vai treinar primeiro
    assert items[0]["state"] == "pronta" and items[0]["family"] == "pp_shift_wing"
