"""MBDyn: o pêndulo, a referência fechada, e a trajetória lida de volta.

O que este arquivo protege: o período de referência é a integral elíptica e não a fórmula de livro (a diferença entre
as duas é a mesma ordem do erro que se quer medir), o ``.mbd`` sai com a gramática que o MBDyn aceita, a leitura do
``.mov`` interpola o cruzamento em vez de arredondar para o passo, e a rodada de verdade — quando há um binário
apontado — fecha contra a forma fechada.
"""
from __future__ import annotations

import math
import os

import pytest

from pinneapple_simulation.external_solvers import mbdyn
from pinneapple_simulation.external_solvers.contract import MULTIBODY, SolverCase, get_solver

COMANDO = os.environ.get(mbdyn.COMMAND_ENV, "")
precisa_mbdyn = pytest.mark.skipif(not COMANDO, reason=f"nenhum MBDyn apontado em {mbdyn.COMMAND_ENV}")


# ---------------------------------------------------------------------------------------- a referência é aritmética
def test_the_exact_period_is_the_elliptic_integral_and_not_the_textbook_formula():
    """``T = 4 sqrt(L/g) K(sin(theta0/2))``. A 5°, 2,007365 s — e a fórmula de pequenas amplitudes dá 2,006409 s, que
    é 0,048 % menor. A segunda é a que teria sido usada por hábito, e é menos exata que o solver que ela julgaria."""
    exato = mbdyn.exact_period(1.0, 9.80665, 5.0)
    pequenas = mbdyn.small_angle_period(1.0, 9.80665)
    assert exato == pytest.approx(2.0073646894898, rel=1e-12)
    assert pequenas == pytest.approx(2.0064092925890407, rel=1e-12)
    assert exato > pequenas
    assert (exato - pequenas) / exato == pytest.approx(0.00047594, rel=1e-4)


def test_the_elliptic_period_falls_back_to_the_textbook_one_as_the_amplitude_goes_to_zero():
    limite = mbdyn.exact_period(1.0, 9.80665, 1e-6)
    assert limite == pytest.approx(mbdyn.small_angle_period(1.0, 9.80665), rel=1e-12)


def test_a_period_that_scales_with_the_square_root_of_the_length():
    assert mbdyn.exact_period(4.0, 9.80665, 5.0) / mbdyn.exact_period(1.0, 9.80665, 5.0) == pytest.approx(2.0)


def test_an_amplitude_outside_what_the_simple_pendulum_describes_is_refused():
    for angulo in (0.0, -3.0, 45.0, 90.0):
        with pytest.raises(ValueError):
            mbdyn.exact_period(1.0, 9.80665, angulo)


# --------------------------------------------------------------------------------------------- o caso e o contrato
def test_the_case_carries_the_reference_class_it_claims():
    caso = SolverCase.pendulum(length=1.0, mass=1.0, angle_deg=5.0)
    assert caso.physics == MULTIBODY
    assert caso.geometry == {"length": 1.0, "angle_deg": 5.0}
    assert caso.material == {"mass": 1.0}
    assert caso.loads and caso.loads[0]["type"] == "gravity"
    with pytest.raises(ValueError):
        SolverCase.pendulum(angle_deg=60.0)                 # fora do que a integral elíptica descreve
    with pytest.raises(ValueError):
        SolverCase.pendulum(length=0.0)


def test_the_input_uses_the_comment_syntax_the_parser_accepts():
    """``--`` é comentário de SQL, não do MBDyn: a primeira linha com ``--`` aborta o parser com "keyword expected".
    Medido em 01/12/2026, e é o tipo de erro que aparece como caso inválido e não como sintaxe."""
    texto = mbdyn.write_input(length=1.0, angle_deg=5.0)
    assert texto.startswith("#")
    assert "--" not in texto
    for bloco in ("begin: data;", "begin: initial value;", "begin: control data;", "begin: nodes;",
                  "begin: elements;", "end: elements;"):
        assert bloco in texto
    assert "rigid bodies: +1;" in texto                     # sem isto: "Body(1) exceeds rigid body elements number"
    assert "gravity: 0., 0., -1., 9.80665;" in texto


def test_the_node_starts_below_the_pin_at_the_release_angle():
    """O nó é o centro de massa: ``(L sin theta0, 0, -L cos theta0)``. Com o sinal trocado em ``z`` o pêndulo fica
    invertido e cai, o que mede outra coisa com a mesma cara."""
    texto = mbdyn.write_input(length=2.0, angle_deg=5.0)
    angulo = math.radians(5.0)
    assert f"{2.0 * math.sin(angulo):.12g}, 0., {-2.0 * math.cos(angulo):.12g}" in texto


def test_a_case_that_is_not_multibody_is_refused_by_the_backend(tmp_path):
    from pinneapple_simulation.external_solvers.contract import CaseUnsupported

    solver = get_solver("mbdyn", workdir=tmp_path)
    with pytest.raises(CaseUnsupported):
        solver.prepare(SolverCase.conduction())


def test_without_a_binary_the_report_names_the_variable_that_points_one(tmp_path, monkeypatch):
    monkeypatch.delenv(mbdyn.COMMAND_ENV, raising=False)
    monkeypatch.setenv("PATH", "")
    relatorio = get_solver("mbdyn", workdir=tmp_path).check_environment()
    assert not relatorio.ok
    assert "mbdyn" in relatorio.why() and mbdyn.COMMAND_ENV in relatorio.explain()


# ---------------------------------------------------------------------------------------------- a leitura do .mov
def _mov(valores: list[float], caminho):
    """Um ``.mov`` sintético: 13 colunas por registro, a posição em ``x`` na segunda."""
    caminho.write_text("\n".join(f"1 {v:.12g} 0. 0. " + "0. " * 9 for v in valores) + "\n")
    return caminho


def test_the_period_is_read_by_interpolating_the_crossing(tmp_path):
    """Quatro vezes o instante do primeiro cruzamento por zero, interpolado entre os dois passos que o cercam. Com
    ``dt = 1e-3`` num período de 2 s, arredondar para o passo custaria 0,05 % — a mesma ordem do que se quer medir."""
    passo = 1e-3
    periodo = 2.0
    valores = [math.cos(2 * math.pi * i * passo / periodo) for i in range(700)]
    caminho = _mov(valores, tmp_path / "caso.mov")
    assert mbdyn.read_period(caminho, passo) == pytest.approx(periodo, rel=2e-3)


def test_a_trajectory_that_never_crosses_zero_says_so(tmp_path):
    caminho = _mov([1.0, 0.9, 0.8, 0.7], tmp_path / "parado.mov")
    with pytest.raises(ValueError, match="não cruzou zero"):
        mbdyn.read_period(caminho, 1e-3)


# ----------------------------------------------------------------------------------------------- a rodada de verdade
@precisa_mbdyn
def test_the_solver_reproduces_the_exact_period(tmp_path):
    """Medido em 01/12/2026 com o MBDyn construído do fonte: 2,0073713 s contra 2,0073647 s exatos — 0,00033 %. A
    tolerância aqui é 0,1 %, folgada para a máquina e apertada o bastante para que a fórmula errada não passe: ela
    erraria por 0,048 %."""
    solver = get_solver("mbdyn", workdir=tmp_path / "caso")
    relatorio = solver.check_environment()
    if not relatorio.ok:
        pytest.skip(f"MBDyn não utilizável aqui: {relatorio.why()[:120]}")
    caso = SolverCase.pendulum(length=1.0, mass=1.0, angle_deg=5.0, time_step=1e-3)
    solver.prepare(caso)
    solver.run()
    estado = solver.wait(timeout=600)
    assert estado.ok, estado.explain()
    resultados = solver.results()
    medido = resultados.scalars["periodo_s"]
    exato = resultados.scalars["periodo_exato_s"]
    assert medido == pytest.approx(exato, rel=1e-3), (medido, exato)
    assert resultados.scalars["erro_periodo_pct"] < 0.1
    assert resultados.scalars["diferenca_das_formulas_pct"] > 0.04     # a de livro erraria mais que o solver
    assert resultados.provenance["physics_domain"] == "multibody"
