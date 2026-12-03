"""O fator de atrito da família do tubo contra o Colebrook da própria biblioteca, e o `n_bends` que faltava.

A família `pp_pipeflow` carregava uma cópia da equação de Colebrook escrita à mão, e a cópia errava o termo de Reynolds:
onde a equação diz ``2.51 / (Re * sqrt(f))``, o código fazia ``2.51 / (Re * (1 / sqrt(f)))`` — o termo saía ``f`` vezes
menor (cerca de 50 vezes com f = 0,02), e o fator passava a se comportar como se o tubo estivesse no regime
completamente rugoso: constante em Reynolds e baixo demais para tubo liso. Em Re = 49 800 e eps/D = 9e-4 dava 0,0192
contra 0,0238 de Colebrook (perda de carga 19 % abaixo) e, para tubo liso (eps = 0,5 um), 0,0095 contra 0,0209 — abaixo
do piso físico de um tubo liso nesse Reynolds.

O que se confere aqui é o campo contra Darcy-Weisbach com o Colebrook canônico de
:mod:`pinneapple_physics.closed_form.pipe_flow`, em quatro rugosidades que cobrem do tubo liso ao ferro fundido, e que
um projeto sem `n_bends` é um trecho reto e não um erro.
"""
from __future__ import annotations

import math

import pytest

from pinneapple_neural.lpm_families_programme import PipeFlow
from pinneapple_neural.lpm_pipeline import DesignSpec
from pinneapple_physics.closed_form.pipe_flow import colebrook

RHO, MU = 998.0, 1.0e-3
COMPRIMENTO_M = 30.0
DIAMETRO_MM = 50.0
VAZAO_M3H = 7.069


def _spec(**geometria: float) -> DesignSpec:
    valores = {"length_m": COMPRIMENTO_M, "diameter_mm": DIAMETRO_MM, "roughness_um": 45.0,
               "bend_radius_ratio": 1.5, "n_bends": 0.0}
    valores.update(geometria)
    return DesignSpec(valores, {"flow_m3h": VAZAO_M3H})


def _darcy_weisbach(rugosidade_um: float) -> float:
    """A perda de carga de Darcy-Weisbach com o fator de Colebrook, calculada aqui à mão, em kPa."""
    diametro = DIAMETRO_MM / 1000.0
    velocidade = (VAZAO_M3H / 3600.0) / (math.pi * diametro ** 2 / 4.0)
    reynolds = RHO * velocidade * diametro / MU
    fator = colebrook(reynolds, rugosidade_um * 1e-6 / diametro)
    return fator * (COMPRIMENTO_M / diametro) * 0.5 * RHO * velocidade ** 2 / 1000.0


@pytest.mark.parametrize("rugosidade_um", [0.5, 5.0, 45.0, 500.0])
def test_a_perda_de_carga_da_familia_e_a_de_darcy_weisbach_com_colebrook(rugosidade_um: float) -> None:
    campo = PipeFlow().field(_spec(roughness_um=rugosidade_um))
    assert float(campo[-1, 0]) == pytest.approx(_darcy_weisbach(rugosidade_um), rel=1e-9)


def test_o_tubo_liso_nao_cai_abaixo_do_piso_de_um_tubo_liso() -> None:
    """Sem o termo de Reynolds, o tubo liso dava 46 % menos perda de carga que o próprio tubo liso permite."""
    liso = float(PipeFlow().field(_spec(roughness_um=0.5))[-1, 0])
    assert liso == pytest.approx(_darcy_weisbach(0.5), rel=1e-6)
    assert liso > 0.0209 * (COMPRIMENTO_M / (DIAMETRO_MM / 1000.0)) * 0.5 * RHO * 1.0 ** 2 / 1000.0 * 0.95


def test_o_fator_cresce_com_o_reynolds_e_nao_e_constante() -> None:
    """Em regime rugoso o fator não depende de Re; no regime de transição ele cai com Re, e é isso que a cópia perdia."""
    familia = PipeFlow()
    fatores = []
    for vazao in (2.0, 4.0, 7.069, 14.138):
        spec = DesignSpec({**_spec().geometry}, {"flow_m3h": vazao})
        diametro = DIAMETRO_MM / 1000.0
        velocidade = (vazao / 3600.0) / (math.pi * diametro ** 2 / 4.0)
        campo = float(familia.field(spec)[-1, 0])
        fatores.append(campo * 1000.0 / ((COMPRIMENTO_M / diametro) * 0.5 * RHO * velocidade ** 2))
    assert fatores[0] > fatores[-1] * 1.3


def test_um_projeto_sem_n_bends_e_um_trecho_reto() -> None:
    """`n_bends` é uma característica discreta; ausente, o projeto é um trecho reto, e não um KeyError."""
    geometria = {"length_m": COMPRIMENTO_M, "diameter_mm": DIAMETRO_MM, "roughness_um": 45.0,
                 "bend_radius_ratio": 1.5}
    sem = PipeFlow().field(DesignSpec(geometria, {"flow_m3h": VAZAO_M3H}))
    com_zero = PipeFlow().field(_spec(n_bends=0.0))
    assert float(sem[-1, 0]) == pytest.approx(float(com_zero[-1, 0]), rel=1e-12)
