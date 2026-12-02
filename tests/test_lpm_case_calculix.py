"""O deck do CalculiX: o que o ``ccx`` lê de volta, e o deslocamento que a resistência dos materiais prevê.

O erro que interessa aqui é o que produz um número plausível: um deck cujo carregamento está distribuído de um jeito
que não fecha (carga igual por nó em vez de por área de face) resolve e devolve um deslocamento 13 % maior, que
**não** converge quando a malha refina. Por isso a conferência é contra a solução fechada — ``u = P·L/E`` e ``σ = P``
— e não contra a malha anterior.
"""
from __future__ import annotations

import pytest

from pinneapple_neural.lpm_case import cad, calculix, meshing
from pinneapple_neural.lpm_case.case import (
    BoundaryCondition,
    CaseDefinition,
    GeometryRejected,
    MeshSpec,
)

requires_ccx = pytest.mark.skipif(not calculix.calculix_available(),
                                  reason="CalculiX (ccx) não instalado nesta máquina")

E, NU, P, L, W = 210e9, 0.3, 1.0e6, 1.0, 0.2


def _bar(h: float = 0.05, *, pressure: float = P) -> CaseDefinition:
    """O quarto de barra: apoio em ``x_min``, tração em ``x_max``, simetria em ``y_min``/``z_min``.

    O quarto (e não a barra inteira) é o que deixa a resposta exata: a barra presa numa ponta tem o encurtamento
    lateral impedido pelo engaste, e o ``SYY`` deixa de ser zero. Com os dois planos de simetria e as duas faces
    livres, o estado é uniaxial puro e ``E``/``ν`` valem sem correção de extremidade.
    """
    geometry = cad.box_surface((0.0, 0.0, 0.0), (L, W, W))
    free = ("wall", BoundaryCondition("traction", {"traction_pa": 0.0}))
    surfaces = {
        "x_min": ("wall", BoundaryCondition("fixed_displacement", {"displacement_m": 0.0})),
        "x_max": ("wall", BoundaryCondition("traction", {"traction_pa": pressure})),
        "y_min": ("symmetry", BoundaryCondition("symmetry")),
        "z_min": ("symmetry", BoundaryCondition("symmetry")),
        "y_max": free,
        "z_max": free,
    }
    return cad.case_from_geometry(geometry, name="barra", surfaces=surfaces, material="steel",
                                  mesh=MeshSpec(kind="structured", h_m=h, solver="calculix"),
                                  characteristic_length_m=1.0)


# ------------------------------------------------------------------------------------- o deck escrito
def test_the_deck_round_trips_through_the_repository_reader():
    """O deck é lido de volta pelo leitor que o repositório já tem: o que o escritor emite é Abaqus de verdade."""
    from pinneapple_data.cae import inp

    case = _bar()
    mesh = meshing.build(case)
    report = calculix.write_deck(case, mesh, "/tmp/lpm-ccx-test-leitura")
    read = inp.read_deck(open(report["deck"], encoding="utf-8").read(), name="job.inp")
    parsed = inp.deck_mesh(read)
    assert parsed.n_cells == report["elements"] == 320
    assert len(parsed.points) == report["nodes"]
    conditions = inp.deck_conditions(read)
    kinds = {entry.get("kind") for entry in conditions}
    assert kinds == {"bc", "load"}                                       # apoios e cargas, as duas famílias
    support = next(entry for entry in conditions if entry["kind"] == "bc")
    assert support["node_ids"]                                             # o apoio tem nós na malha
    assert "ux" in str(support["detail"])                                  # o dof prescrito aparece no detalhe
    text = open(report["deck"], encoding="utf-8").read()
    for keyword in ("*NODE", "*ELEMENT", "*NSET", "*MATERIAL", "*ELASTIC", "*SOLID SECTION", "*STEP",
                    "*STATIC", "*BOUNDARY", "*CLOAD", "*NODE PRINT", "*NODE FILE", "*EL FILE", "*END STEP"):
        assert keyword in text, keyword
    assert report["element_types"] == ["C3D8"]
    assert report["units"].startswith("SI")


def test_the_traction_is_shared_by_area_and_not_by_node():
    """A carga consistente: cada face leva a sua área, e cada nó a parte das faces a que pertence.

    Somada, a carga nodal tem de devolver ``P·A`` — a força prescrita. A divisão igual por nó (o erro que este
    escritor cometeu primeiro) erra por 13 % porque um canto pertence a uma face e um nó de aresta a duas.
    """
    case = _bar(h=0.05)
    report = calculix.write_deck(case, meshing.build(case), "/tmp/lpm-ccx-test-carga")
    traction = next(load for load in report["loads"] if load["kind"] == "traction")
    total = sum(float(value) for value in traction["shares"].values())
    assert total == pytest.approx(P * W * W, rel=1e-12)                  # 1e6 · 0,04 = 4e4 N
    assert traction["dof"] == 1                                          # a tração é normal a x
    assert len(traction["shares"]) == 25                                 # a face 5×5 de nós
    assert max(float(value) for value in traction["shares"].values()) < float(
        min(traction["shares"].values())) * 5                            # nada de nó com peso desproporcional


def test_the_deck_refuses_a_multi_component_case_without_naming_one():
    """Um caso com duas peças exige contato ``*TIE``, que o escritor não inventa: ele recusa e lista os componentes."""
    geometry = cad.box_surface((0.0, 0.0, 0.0), (0.4, 0.3, 0.2))
    surfaces = {name: ("wall", BoundaryCondition("fixed_support")) for name in geometry.names()}
    case = cad.case_from_geometry(geometry, name="uma", surfaces=surfaces, material="steel",
                                  mesh=MeshSpec(kind="structured", h_m=0.1, solver="calculix"))
    from dataclasses import replace

    second = replace(case.components["body"], name="outra")
    case.components["outra"] = second
    with pytest.raises(GeometryRejected, match="componente"):
        calculix.write_deck(case, meshing.build(case), "/tmp/lpm-ccx-test-duas")


def test_a_free_standing_body_is_refused_before_the_solver():
    """Sem nenhum apoio prescrito o corpo gira livre e o ccx não converge: a recusa acontece na escrita."""
    geometry = cad.box_surface((0.0, 0.0, 0.0), (0.4, 0.3, 0.2))
    surfaces = {name: ("wall", BoundaryCondition("traction", {"traction_pa": 1.0})) for name in geometry.names()}
    case = cad.case_from_geometry(geometry, name="solto", surfaces=surfaces, material="steel",
                                  mesh=MeshSpec(kind="structured", h_m=0.1, solver="calculix"))
    with pytest.raises(GeometryRejected):
        calculix.write_deck(case, meshing.build(case), "/tmp/lpm-ccx-test-solto")


# ------------------------------------------------------------------------------------- o ccx de verdade
@requires_ccx
def test_the_quarter_bar_gives_the_exact_displacement_and_stress():
    """``u_x = P·L/E`` e ``σ_xx = P``: a solução fechada do estado uniaxial, na máquina, em 0,1 s."""
    case = _bar(h=0.05)
    report = calculix.write_deck(case, meshing.build(case), "/tmp/lpm-ccx-test-exato")
    execution = calculix.run("/tmp/lpm-ccx-test-exato")
    assert execution["converged"] and not execution["fatal"]
    result = calculix.read_result("/tmp/lpm-ccx-test-exato")
    axial = result["sets"]["NALL"]["max_component_m"]["ux"]
    assert axial == pytest.approx(P * L / E, rel=1e-4)                   # 4,7619e-6 m
    assert result["stress"]["SXX"] == pytest.approx(P, rel=1e-3)
    assert abs(result["stress"]["SYY"]) < 1e-3 * P                       # uniaxial: sem tensão lateral
    assert report["elements"] == 320
    # a magnitude é maior que a componente axial porque inclui a contração de Poisson nas faces livres: é o número
    # certo para "quanto a peça andou", e o errado para comparar com P·L/E — os dois são reportados
    assert result["max_displacement_m"] > axial


@requires_ccx
def test_the_reaction_balances_the_applied_load():
    """A soma das reações do apoio é a carga aplicada, com o sinal trocado — o equilíbrio que fecha o deck."""
    case = _bar(h=0.05)
    report = calculix.write_deck(case, meshing.build(case), "/tmp/lpm-ccx-test-reacao")
    calculix.run("/tmp/lpm-ccx-test-reacao")
    from pinneapple_data.cae import ccx as ccx_reader

    dat = (calculix.Path("/tmp/lpm-ccx-test-reacao") / "job.dat").read_text(encoding="utf-8", errors="replace")
    totals = ccx_reader.read_totals(dat)                                 # os blocos *NODE PRINT, TOTALS=ONLY
    # o total sobre NALL é zero por construção: reação e carga aplicada se cancelam nó a nó. O que mede o equilíbrio
    # é o total do conjunto apoiado, e por isso o deck o imprime separado
    assert abs(totals["NALL"].values[0]) < 1e-6 * report["reaction_hint_n"]
    reaction_x = totals["X_MIN"].values[0]
    # o apoio segura a tração: força de reação igual e oposta à carga total aplicada na face livre
    assert reaction_x == pytest.approx(-report["reaction_hint_n"], rel=1e-6)
    assert abs(totals["Y_MIN"].values[0]) < 1e-6 * report["reaction_hint_n"]   # simetria não reage em x
