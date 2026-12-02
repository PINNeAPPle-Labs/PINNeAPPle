"""O aerofólio que deixou de ser fórmula: geometria, parede e a régua publicada da conversão.

A conversão de uma família ``reduzida`` para ``solver`` só vale se a geometria nova contiver as formas verificadas e se
o campo tiver contra o que ser comparado. Os três testes que importam aqui não rodam solver nenhum:

* a parametrização de três números reproduz **exatamente** as quatro formas NACA que a campanha publicada rodou — se
  ela não reproduzisse, a verificação compararia duas geometrias diferentes e o erro medido não seria do solver;
* a parede são os 228 painéis que a família declara, com a normal para fora do corpo — o campo e os pontos têm de sair
  na mesma ordem, senão o ``Cp`` de um painel é comparado com o de outro;
* um projeto que não é nenhuma das quatro formas **não** é comparado com o vizinho mais próximo: a família diz que
  não tem régua, em vez de fabricar um erro pequeno.

O caso resolvido de verdade (≈ 100 s) fica atrás de ``PINNEAPPLE_SLOW_GATES=1``.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

from pinneapple_neural.lpm_families_solver import AirfoilRans, _naca_shape, openfoam_available
from pinneapple_neural.lpm_pipeline import DesignSpec, build
from pinneapple_neural.lpm_routes import route_for

FAMILY = AirfoilRans()
#: as quatro formas que a campanha publicada rodou, nos três números desta família
CAMPAIGN_SHAPES = {"NACA 0012": (12.0, 0.0), "NACA 2412": (12.0, 2.0), "NACA 4412": (12.0, 4.0),
                   "NACA 4415": (15.0, 4.0)}


def _spec(thickness: float, camber: float, alpha: float = 4.0, reynolds_million: float = 4.0) -> DesignSpec:
    return DesignSpec(geometry={"thickness_pct": thickness, "camber_pct": camber, "camber_pos": 0.4},
                      operating={"alpha_deg": alpha, "reynolds_million": reynolds_million},
                      label=f"NACA {int(camber)}{int(thickness):02d} a {alpha:g}")


def test_the_three_numbers_reproduce_the_four_shapes_the_campaign_ran():
    """A parametrização nova contém as formas verificadas, e não apenas parecidas com elas."""
    from pinneapple_design.aero.geometry import REFERENCE

    for name, (thickness, camber) in CAMPAIGN_SHAPES.items():
        np.testing.assert_allclose(_naca_shape(thickness, camber, 0.4), REFERENCE[name], atol=1e-12, err_msg=name)


def test_the_wall_is_the_declared_number_of_panels_with_the_normal_pointing_out():
    points, normals = FAMILY.points_and_normals(_spec(12.0, 2.0))
    assert points.shape == (FAMILY.n_points, 2) and normals.shape == points.shape
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-9)
    # a parede é fechada e a normal é para fora: o fluxo dela através do contorno fechado é positivo, e cada painel
    # aponta para longe do centro do corpo (a seção é convexa, então nenhum painel pode apontar para dentro)
    following = np.roll(points, -1, axis=0)
    length = np.linalg.norm(following - points, axis=1)
    assert float(np.sum((normals * ((points + following) / 2 - [0.5, 0.0])).sum(1) * length)) > 0.0
    assert np.all((normals * (points - [0.5, 0.0])).sum(1) > -1e-6)


def test_the_family_refuses_a_design_outside_the_naca_box():
    assert FAMILY.validate(_spec(12.0, 2.0)) == ""
    assert "thickness_pct" in FAMILY.validate(_spec(30.0, 2.0))
    assert "alpha_deg" in FAMILY.validate(_spec(12.0, 2.0, alpha=40.0))
    assert "camber_pos" in FAMILY.validate(DesignSpec(geometry={"thickness_pct": 12.0, "camber_pct": 2.0,
                                                                "camber_pos": 1.4},
                                                      operating={"alpha_deg": 4.0, "reynolds_million": 4.0}))


def test_a_design_that_is_not_one_of_the_four_is_not_compared_with_its_neighbour():
    """Sem régua publicada, a verificação diz que não tem — não devolve o erro do vizinho mais próximo."""
    answer = FAMILY.campaign_error(_spec(10.5, 3.0))
    assert answer["available"] is False and "NACA" in answer["note"]
    off_grid = FAMILY.campaign_error(_spec(12.0, 2.0, alpha=3.0))
    assert off_grid["available"] is False and "3" in off_grid["note"]


def test_the_route_says_it_is_a_live_solver_and_what_it_costs():
    route = route_for("pp_airfoil_cfd", "solver")
    assert route.backend == "openfoam" and route.status == "ready"
    assert route.available == openfoam_available()
    # um caso de ~100 s não cabe numa requisição: é o que justifica o caminho de fila
    assert (route.seconds or 0.0) > 40.0


@pytest.mark.skipif(not (openfoam_available() and os.environ.get("PINNEAPPLE_SLOW_GATES")),
                    reason="o caso custa ~100 s: o portão lento roda com PINNEAPPLE_SLOW_GATES=1 e OpenFOAM instalado")
def test_the_solver_reproduces_the_published_run_of_the_same_shape():
    """Solver contra solver: a corrida é reescrita e resolvida aqui, e a régua é a linha publicada da campanha."""
    spec = _spec(12.0, 2.0, alpha=4.0)
    design = build(FAMILY, spec)
    assert design.target.shape == (FAMILY.n_points, 1)
    answer = FAMILY.campaign_error(spec)
    assert answer["available"] is True, answer["note"]
    assert abs(answer["cl_relative"]) < 0.02, answer
    assert abs(answer["cd_relative"]) < 0.02, answer
    assert answer["cp_l2_relative"] < 0.02, answer
    # o Cp que a família devolve fecha com o Cl que o solver reporta: a diferença é o atrito, 3e-5 neste caso
    metrics = FAMILY.engineering_metrics(spec, design.points, design.target)
    assert abs(metrics["cl"] - metrics["cl_pressure"]) < 1e-3, metrics
    assert metrics["cp_min"] < -1.0        # o pico de sucção do NACA 2412 a 4 graus, na escala física do Cp
