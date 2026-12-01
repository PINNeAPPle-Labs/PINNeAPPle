"""A cadeia de retomada: o que é lançável, o que está bloqueado, e por que a lista não pode prometer máquina.

O que estes testes protegem é a diferença entre "tem comando" e "está bloqueado": uma cadeia que lista como lançável
um item cujo extrator não existe faz alguém esperar nove horas por nada — foi o que aconteceu antes de as rodadas
virarem dado, quando cada uma era um script em /tmp.
"""
from __future__ import annotations

from benchmarks import lpm_cadeia as C
from benchmarks.lpm_fila import FILA


def test_every_chain_entry_points_at_a_queue_item():
    ids = {i.id for i in FILA}
    for rodada in C.CADEIA:
        assert rodada.item_id in ids, f"{rodada.item_id} não está na fila"


def test_an_entry_without_a_command_says_why_and_the_other_way_round():
    """Sem comando, tem bloqueio; com comando, não tem bloqueio. O contrário seria ambiguidade disfarçada."""
    for rodada in C.CADEIA:
        if rodada.argv:
            assert not rodada.bloqueio, f"{rodada.item_id}: tem comando e bloqueio ao mesmo tempo"
        else:
            assert rodada.bloqueio, f"{rodada.item_id}: não é lançável e não diz por quê"


def test_the_only_runnable_entry_today_is_the_wing_seeds_and_it_carries_three_of_them():
    prontas = C.executaveis()
    ids = [d.rodada.item_id for d in prontas]
    assert "wing_padrao" in ids
    asa = next(d for d in prontas if d.rodada.item_id == "wing_padrao")
    assert "--replicates" in asa.comando and "3" in asa.comando
    assert asa.comando[:2] == ("-m",) or "-m" in asa.comando
    assert "benchmarks.lpm_campaign" in asa.comando


def test_the_blocked_ones_are_listed_with_a_reason_and_never_as_runnable():
    bloqueadas = C.bloqueadas()
    assert {r.item_id for r in bloqueadas} >= {"opm", "wing3d"}
    for rodada in bloqueadas:
        assert rodada.bloqueio and not rodada.executavel


def test_starting_at_an_entry_skips_what_comes_before_it():
    assert C.executaveis(de="opm") == []                    # o OPM está bloqueado: nada a lançar dali para frente
    assert [d.rodada.item_id for d in C.executaveis(de="wing_padrao")] == ["wing_padrao"]


def test_a_finished_item_never_enters_the_chain_again():
    """O carro e a licença fecharam; a cadeia não pode voltar a oferecê-los."""
    feitos = {i.id for i in FILA if i.estado == "feito"}
    assert not ({r.item_id for r in C.CADEIA} & feitos)
    assert not ({d.rodada.item_id for d in C.executaveis()} & feitos)
