"""As duas famílias cuja referência é um solver: o que o campo tem de mostrar para valer como referência.

Todo o resto do catálogo fecha a referência numa forma que este repositório implementa — e é por isso que um erro de
sinal ou de fator aparece como um campo errado contra a fórmula. Estas duas não têm fórmula do outro lado: a
referência é o OpenFOAM e o CalculiX, então o que se confere aqui é o que um solver pode errar sem avisar — não
convergiu, a malha move o campo, ou o campo não fecha com a estática do caso.

Os dois testes correm alguns segundos de verdade (um caso de CFD e quatro de contato) porque conferir um solver com
um número inventado não confere nada.
"""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_neural.lpm_families_solver import (
    ChannelBump,
    ContactBlock,
    calculix_available,
    openfoam_available,
)
from pinneapple_neural.lpm_pipeline import DesignSpec

needs_openfoam = pytest.mark.skipif(not openfoam_available(), reason="o OpenFOAM não está instalado nesta máquina")
needs_calculix = pytest.mark.skipif(not calculix_available(), reason="o CalculiX não está instalado nesta máquina")


def _bump() -> DesignSpec:
    return DesignSpec({"blockage": 0.25, "bump_length_ratio": 1.2},
                      {"inlet_velocity_m_s": 0.08, "reynolds": 160.0})


def _contact(tilt_um: float, indentation_um: float) -> DesignSpec:
    return DesignSpec({"height_mm": 40.0, "width_ratio": 1.0, "tilt_um": tilt_um},
                      {"indentation_um": indentation_um, "friction": 0.3, "youngs_gpa": 200.0})


# ----------------------------------------------------------------------------------------------- o canal com degrau
@needs_openfoam
def test_the_channel_bump_field_comes_from_a_converged_case_and_the_case_is_the_one_it_declares():
    """Um caso que parou no limite de iterações devolve um campo finito e sem significado — ele não pode passar."""
    family = ChannelBump()
    spec = _bump()
    field = family.field(spec)
    report = family.solve_report(spec)
    assert report["converged"], "o caso do OpenFOAM não convergiu: o campo não é referência"
    assert field.shape == (family.n_points, family.n_fields)
    assert np.all(np.isfinite(field))
    assert float(np.std(field)) > 1e-6, "o Cp não varia ao longo do degrau"


@needs_openfoam
def test_the_channel_bump_is_where_the_mesh_stops_moving_it():
    """O erro da malha não pode ser maior que a tolerância que a família promete ao modelo."""
    family = ChannelBump()
    convergence = family.mesh_convergence(_bump())
    assert convergence["refined_relative_l2_on_cp"] < family.tolerance, convergence


@needs_openfoam
def test_the_bump_costs_drag_and_the_suction_sits_on_its_top():
    """A integral do Cp em cada face é a força que o degrau custa; o pico de sucção é no topo, não na parede."""
    family = ChannelBump()
    spec = _bump()
    points, _ = family.points_and_normals(spec)
    metrics = family.engineering_metrics(spec, points, family.field(spec))
    assert metrics["cd_bump"] > 0.0, metrics
    assert metrics["cp_suction_peak"] < 0.0, metrics
    assert np.isfinite(metrics["cp_gap"])


# -------------------------------------------------------------------------------------------------- o contato
@needs_calculix
def test_the_contact_pressure_closes_with_the_reaction_the_solver_measured():
    """A pressão de contato tem de fechar por estática com a reação do apoio, não com otimismo."""
    family = ContactBlock()
    spec = _contact(tilt_um=5.0, indentation_um=15.0)
    field = family.field(spec)
    assert family.solve_report(spec)["converged"]
    assert float(field.min()) >= 0.0, "pressão de contato negativa: contato unilateral não puxa"
    assert family.equilibrium_error(spec) < 0.05, family.equilibrium_error(spec)


@needs_calculix
def test_a_tilted_seat_loads_one_edge_and_a_flat_one_loads_the_whole_face():
    """A cunha concentra a pressão onde a folga fecha; a face paralela carrega a interface inteira e por igual."""
    family = ContactBlock()
    # a cunha só fica parcialmente fechada quando a folga é maior que a indentação — o limite que ``validate`` guarda
    tilted, flat = _contact(tilt_um=8.0, indentation_um=6.0), _contact(tilt_um=0.0, indentation_um=20.0)
    tilted_field = family.field(tilted)[:, 0]
    flat_field = family.field(flat)[:, 0]
    # na cunha, o lado aberto não encosta: é o lado da folga que fica sem carga
    assert tilted_field[0] < 0.2 * tilted_field[-1], (tilted_field[0], tilted_field[-1])
    # e a face paralela é praticamente uniforme, que é o que uma sapata alinhada faz
    assert np.ptp(flat_field) < 0.35 * float(np.mean(flat_field)), (float(np.ptp(flat_field)), float(np.mean(flat_field)))
    # crescer a indentação carrega mais, com o mesmo material — e a comparação é em MPa, porque o *campo* é
    # adimensional de propósito (a razão p/(E·δ/h) é ~invariante em δ, que é justamente o que a normalização compra)
    deeper = _contact(tilt_um=0.0, indentation_um=30.0)
    deeper_points, _ = family.points_and_normals(deeper)
    flat_points, _ = family.points_and_normals(flat)
    deeper_mean = family.engineering_metrics(deeper, deeper_points, family.field(deeper))["mean_pressure_mpa"]
    flat_mean = family.engineering_metrics(flat, flat_points, family.field(flat))["mean_pressure_mpa"]
    assert deeper_mean > flat_mean, (deeper_mean, flat_mean)


@needs_calculix
def test_the_contact_refuses_a_seat_that_is_almost_all_open():
    """Poucos nós em contato fazem a própria integral da referência errar 8% — a família recusa antes disso."""
    family = ContactBlock()
    assert family.validate(_contact(tilt_um=10.0, indentation_um=2.0))
    assert not family.validate(_contact(tilt_um=5.0, indentation_um=10.0))


@needs_calculix
def test_the_contact_field_does_not_move_with_the_mesh():
    family = ContactBlock()
    convergence = family.mesh_convergence(_contact(tilt_um=4.0, indentation_um=20.0))
    assert convergence["refined_relative_l2_on_pressure"] < 0.05, convergence


@needs_calculix
def test_the_breakeven_measures_the_solver_and_not_its_cache():
    """Duas medidas seguidas do mesmo caso não podem divergir por um fator de mil: a segunda é o solver de novo.

    O `pp_channelbump` mediu 5,4 s e depois "nunca paga o próprio custo", com o mesmo caso, porque o corpo já estava no
    cache do solver. O ponto de equilíbrio é o argumento comercial do método; medido em cima do cache, ele diz o
    contrário do que acontece.
    """
    from benchmarks.lpm_breakeven import solve_seconds

    family = ContactBlock()
    specs = [_contact(tilt_um=3.0, indentation_um=12.0), _contact(tilt_um=1.0, indentation_um=9.0)]
    first = solve_seconds(family, specs, repeat=1)
    second = solve_seconds(family, specs, repeat=1)
    assert first and second
    assert second > 0.2 * first, (first, second)


@needs_openfoam
def test_a_case_that_did_not_converge_is_not_served_from_the_cache(tmp_path, monkeypatch):
    """16 de 743 casos do canal rodaram sem convergir e o campo deles entrava no dataset como se fosse solução.

    O cache guarda o campo e o veredito; servir o campo sem olhar o veredito é o mesmo erro na segunda rodada, e é o
    que este teste prende: um caso reprovado levanta, não devolve.
    """
    from pinneapple_neural import lpm_families_solver as solver

    family = ChannelBump()
    spec = _bump()
    monkeypatch.setattr(solver, "_cache_root", lambda: tmp_path)
    signature = solver._signature({"family": family.name, "geometry": spec.geometry, "operating": spec.operating,
                                   "case": solver.CASE_VERSION, "cells": []})
    directory = tmp_path / family.name / signature
    directory.mkdir(parents=True)
    np.save(directory / "field.npy", np.zeros((family.n_points, family.n_fields)))
    (directory / "seconds.json").write_text('{"seconds": 12.0, "cells": "default", "converged": false}')
    with pytest.raises(solver.CaseNotConverged):
        family.field(spec)


# ---------------------------------------------------------------------------------------------- a cavidade de Ghia
def _cavity(reynolds: float, aspect: float = 1.0) -> DesignSpec:
    return DesignSpec({"aspect": aspect}, {"reynolds": reynolds})


@needs_openfoam
@pytest.mark.parametrize("reynolds,limit_u,limit_v", [(100.0, 0.08, 0.16), (400.0, 0.10, 0.18)])
def test_the_cavity_reproduces_the_profile_ghia_measured(reynolds, limit_u, limit_v):
    """A referência desta família é verificada contra um tanque, não só contra ela mesma.

    Ghia, Ghia e Shin publicaram os perfis u(y) e v(x) medidos no centro da cavidade quadrada. Se o caso que produz o
    campo não reproduz essa tabela, o campo é do solver e não da física — e o held-out do modelo mediria a diferença
    entre os dois. Os limites são os medidos na malha de 64 células: 4,8% e 7,2% em u, 12% em v (v é uma componente
    pequena, com pico 0,25, e por isso o limite dela é maior).
    """
    from pinneapple_neural.lpm_families_solver import CavityGhia

    family = CavityGhia()
    verdict = family.ghia_error(_cavity(reynolds))
    assert verdict["converged"], verdict
    assert verdict["u_l2_relative"] < limit_u, verdict
    assert verdict["v_l2_relative"] < limit_v, verdict


@needs_openfoam
def test_the_cavity_refuses_a_reynolds_the_steady_solver_cannot_hold():
    """Acima de Re 1000 o estacionário não existe nestas malhas: o caso é recusado em vez de entregar um campo."""
    from pinneapple_neural.lpm_families_solver import CavityGhia

    family = CavityGhia()
    assert family.validate(_cavity(2000.0))
    assert not family.validate(_cavity(400.0))


@needs_openfoam
def test_the_cavity_field_does_not_move_with_the_mesh():
    from pinneapple_neural.lpm_families_solver import CavityGhia

    family = CavityGhia()
    convergence = family.mesh_convergence(_cavity(100.0))
    assert convergence["refined_relative_l2_on_velocity"] < 0.05, convergence
