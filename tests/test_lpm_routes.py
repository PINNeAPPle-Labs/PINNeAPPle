"""As rotas e o caminho direto: toda família responde a uma das três, e um projeto fora da faixa é recusado com o motivo.

O que este arquivo protege: a decisão de produto que separa calculadora, solver e surrogate não pode virar uma
etiqueta sem consequência. Uma rota indisponível tem de dizer **por quê**; a calculadora tem de devolver o campo sem
passar por modelo; o caminho direto tem de recusar antes de gastar o tempo quando o caso custa mais que o orçamento.
"""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_neural.lpm_direct import RESULT_SCHEMA, expected_keys, run
from pinneapple_neural.lpm_families_3d import families_3d
from pinneapple_neural.lpm_fidelity import VERDICTS
from pinneapple_neural.lpm_pipeline import families
from pinneapple_neural.lpm_routes import KINDS, catalogue, route_for, routes

ALL = {**families(), **families_3d()}


def test_every_family_in_the_catalogue_declares_the_three_routes():
    data = catalogue()
    assert data["n_families"] == len(ALL) == 69
    for name, entry in data["families"].items():
        kinds = {route["kind"] for route in entry["routes"]}
        assert kinds == set(KINDS), name
        assert entry["tier"] in VERDICTS[name][0], name
        for route in entry["routes"]:
            if not route["available"]:
                assert route["why"], f"{name}/{route['kind']}: indisponível sem motivo não é uma resposta"


def test_a_route_that_is_planned_names_the_backend_that_would_make_it_real():
    """Uma rota ``planned`` é a conversão que falta: ela carrega o backend e a nota, não uma promessa vazia."""
    planned = [(name, route) for name in ALL for route in routes(name) if route.status == "planned"]
    assert planned, "o catálogo não pode estar todo pronto: a conversão das reduzidas é o trabalho em aberto"
    for name, route in planned:
        assert route.why, f"{name}/{route.kind}: uma rota planejada diz por que ainda não está pronta"


def test_the_three_live_solvers_are_available_when_their_binary_is():
    from pinneapple_neural.lpm_families_solver import calculix_available, openfoam_available

    esperado = {"pp_cavity_ghia": openfoam_available(), "pp_channelbump": openfoam_available(),
                "pp_contact2d": calculix_available()}
    for name, binario in esperado.items():
        route = route_for(name, "solver")
        assert route.available == binario, f"{name}: disponibilidade não bate com o binário instalado"


def test_the_published_campaigns_are_available_because_the_field_comes_from_a_solver():
    for name in ("pp_airfoil_rans", "pp_car", "pp_reservoir_opm"):
        route = route_for(name, "solver")
        assert route.status == "ready" and "campanha" in route.backend, name


def test_a_formula_family_runs_directly_and_says_it_did_not_use_a_model():
    result = run("pp_plate", {"hole_mm": 8.0, "plate_width_mm": 200.0, "thickness_mm": 4.0},
                 {"tension_mpa": 100.0})
    assert result["schema"] == RESULT_SCHEMA
    assert result["route"] == "calculator" and result["backend"] == "formula"
    assert result["trust"] == "computed_directly_from_the_reference"
    assert result["n_points"] > 0 and result["summary"]
    assert result["seconds"] < 5.0


def test_a_design_outside_the_reference_range_is_refused_with_the_family_reason():
    with pytest.raises(ValueError, match="fora da faixa|reynolds"):
        run("pp_cavity_ghia", {"aspect": 1.0}, {"reynolds": 50000.0})


def test_a_key_the_family_does_not_take_is_named_with_the_list_of_what_it_does():
    with pytest.raises(KeyError) as erro:
        run("pp_plate", {"diametro": 10.0}, {"tension_mpa": 100.0})
    assert "hole_mm" in str(erro.value)          # a mensagem diz o que a família espera


def test_the_expected_keys_come_from_the_family_and_not_from_a_guess():
    keys = expected_keys("pp_cavity_ghia")
    assert keys["geometry"] == sorted(ALL["pp_cavity_ghia"].geometry_params)
    assert keys["operating"] == sorted(ALL["pp_cavity_ghia"].operating_params)


def test_the_direct_result_holds_the_field_beside_the_numbers(tmp_path):
    result = run("pp_plate", {"hole_mm": 8.0, "plate_width_mm": 200.0, "thickness_mm": 4.0},
                 {"tension_mpa": 100.0}, out=tmp_path)
    assert result["artifacts"]["result"].endswith("result.json")
    stored = np.load(result["artifacts"]["field"])
    assert stored["points"].shape[1] == 2 and stored["field"].shape[0] == stored["points"].shape[0]
