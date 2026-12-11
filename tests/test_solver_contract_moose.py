"""MOOSE: o ``.i`` escrito dos valores, o CSV lido de volta e os extremos julgados pela forma fechada.

O que estes testes **não** fazem: rodar o MOOSE. O ``moose-opt`` não está nesta máquina, e MOOSE não é distribuído como
binário — é compilado do fonte com o libMesh e o PETSc. O teste de ponta a ponta usa um app de mentira (um script que
escreve o CSV ``results.csv`` e a linha de versão), e ele exercita o caminho ``prepare`` -> ``run`` -> ``status`` ->
``results``; **não** mede física: os números que ele devolve são escritos por ele mesmo. A corrida de verdade é o último
teste, e ele é pulado onde não há app.
"""
from pathlib import Path

import pytest

from pinneapple_simulation.external_solvers import SolverCase, get_solver, moose, solver_names
from pinneapple_simulation.external_solvers.contract import (
    HEAT_TRANSFER,
    CaseUnsupported,
    SolverUnavailable,
    conduction_profile,
)

PRONTO = bool(moose.command())


def stub_app(tmp_path: Path, *, t_max: float = 400.0, t_min: float = 300.0, version: str = "1.2.3") -> Path:
    """Um app de mentira: escreve o CSV que o caso declara e a linha de versão. Não resolve nada."""
    script = tmp_path / "fake_moose.sh"
    script.write_text("#!/bin/sh\n"
                      f"echo 'MOOSE Version: {version}'\n"
                      f"printf 'time,T_max,T_min\\n0,{t_max},{t_min}\\n1,{t_max},{t_min}\\n' > {moose.CSV}\n",
                      encoding="utf-8")
    script.chmod(0o755)
    return script


# --------------------------------------------------------------------------- o que o .i carrega
def test_the_input_carries_the_case_values_in_every_block(tmp_path):
    """A malha, a condutividade, a fonte, as duas temperaturas e o arquivo de saída vêm todos do caso."""
    solver = get_solver("moose", workdir=str(tmp_path))
    solver.prepare(SolverCase.conduction(L=2.0, H=0.5, k=3.5, source=120.0, T_left=310.0, T_right=420.0,
                                         nx=8, ny=4))
    texto = (tmp_path / moose.INPUT).read_text(encoding="utf-8")

    bloco_malha = texto[texto.index("[Mesh]"):texto.index("[Variables]")]
    assert "  nx = 8" in bloco_malha and "  ny = 4" in bloco_malha
    assert "  xmax = 2.0" in bloco_malha and "  ymax = 0.5" in bloco_malha
    assert "    prop_values = '3.5'" in texto                    # coef, que é o nome que o Diffusion lê
    assert "    value = 120.0" in texto                          # o termo de fonte
    assert "    boundary = left" in texto and "    value = 310.0" in texto
    assert "    boundary = right" in texto and "    value = 420.0" in texto
    assert "  file_base = results" in texto and "  type = CSV" in texto
    assert "  type = Diffusion" in texto and "  type = BodyForce" in texto
    with pytest.raises(ValueError, match="área"):
        moose.write_input(bounds=(0.0, 0.0, 0.0, 1.0))


def test_a_case_the_backend_does_not_run_is_refused(tmp_path):
    solver = get_solver("moose", workdir=str(tmp_path))
    with pytest.raises(CaseUnsupported, match="heat_transfer"):
        solver.prepare(SolverCase.cantilever())
    with pytest.raises(CaseUnsupported, match="2-D"):
        solver.prepare(SolverCase(physics=HEAT_TRANSFER, dimension=3, geometry={"L": 1.0, "H": 1.0},
                                  material={"k": 1.0}, mesh={"nx": 2, "ny": 2}))
    with pytest.raises(CaseUnsupported, match="prescribed temperature"):
        solver.prepare(SolverCase(physics=HEAT_TRANSFER, dimension=2, geometry={"L": 1.0, "H": 1.0},
                                  material={"k": 1.0}, mesh={"nx": 2, "ny": 2}))


# --------------------------------------------------------------------------- o CSV lido de volta
def test_the_reader_parses_the_csv_by_column_name(tmp_path):
    caminho = tmp_path / "results.csv"
    caminho.write_text("time,T_max,T_min\n0,400,300\n1,410,305\n", encoding="utf-8")
    lido = moose.read_csv(caminho, required=("time", "T_max", "T_min"))
    assert lido["time"] == [0.0, 1.0] and lido["T_max"] == [400.0, 410.0] and lido["T_min"] == [300.0, 305.0]


def test_the_reader_refuses_a_csv_that_does_not_match_its_header(tmp_path):
    """Ler por posição um cabeçalho que mudou daria o número errado com o nome certo."""
    caminho = tmp_path / "results.csv"
    caminho.write_text("time,T_max\n0,400\n1,410,300\n", encoding="utf-8")
    with pytest.raises(ValueError, match="colunas"):
        moose.read_csv(caminho)
    caminho.write_text("time,T_min\n0,300\n", encoding="utf-8")
    with pytest.raises(ValueError, match="T_max"):
        moose.read_csv(caminho, required=("time", "T_max"))


# --------------------------------------------------------------------------- a forma fechada
def test_the_closed_form_extremes_are_the_hand_calculation():
    """A parábola ``T = T0 + (T1-T0)x/L + s x (L-x)/(2k)``: sem fonte os extremos estão nos contornos, com fonte no meio."""
    assert moose.conduction_extremes(L=1.0, k=2.0, source=0.0, left=300.0, right=400.0) == (300.0, 400.0)
    assert moose.conduction_extremes(L=1.0, k=1.0, source=-100.0, left=0.0, right=0.0) == (-12.5, 0.0)
    assert moose.conduction_extremes(L=1.0, k=1.0, source=100.0, left=0.0, right=0.0) == (0.0, 12.5)


def test_the_closed_form_extremes_agree_with_the_profile_it_comes_from():
    """A mesma conta por dois caminhos: o extremo resolvido à mão e o mínimo e o máximo do perfil amostrado."""
    import numpy as np

    caso = SolverCase.conduction(L=1.0, H=1.0, k=2.0, source=80.0, T_left=200.0, T_right=260.0)
    x = np.linspace(0.0, 1.0, 20001)
    perfil = np.asarray(conduction_profile(caso, x), dtype=float)
    extremos = moose.conduction_extremes(L=1.0, k=2.0, source=80.0, left=200.0, right=260.0)
    assert extremos == pytest.approx((float(perfil.min()), float(perfil.max())), abs=1e-6)


# --------------------------------------------------------------------------- o veredito de ambiente
def test_the_environment_verdict_says_what_is_missing_and_the_fix(tmp_path, monkeypatch):
    monkeypatch.delenv(moose.COMMAND_ENV, raising=False)
    monkeypatch.setattr(moose, "find_binary", lambda name=moose.BINARY: None)
    report = get_solver("moose", workdir=str(tmp_path)).check_environment()

    assert not report.ok
    assert moose.COMMAND_ENV in report.missing[0].fix
    assert "MOOSE version" in report.explain()
    with pytest.raises(SolverUnavailable, match="moose-opt"):
        report.raise_if_missing()


def test_the_environment_verdict_accepts_a_command_line(tmp_path, monkeypatch):
    monkeypatch.setenv(moose.COMMAND_ENV, "/caminho/para/minha-app-opt")
    assert get_solver("moose", workdir=str(tmp_path)).check_environment().ok
    assert moose.command() == ["/caminho/para/minha-app-opt"]


def test_the_verdict_never_raises_even_when_the_probe_does(tmp_path, monkeypatch):
    def explode(**_: object) -> list[str]:
        raise OSError("o PATH não respondeu")

    monkeypatch.setattr(moose, "command", explode)
    report = get_solver("moose", workdir=str(tmp_path)).check_environment()
    assert not report.ok and "o PATH não respondeu" in report.missing[0].detail


def test_the_backend_is_registered_under_its_own_name():
    assert "moose" in solver_names()


# --------------------------------------------------------------------------- o caminho inteiro, com um app de mentira
def test_the_pipeline_reports_the_extremes_and_the_closed_form_error(tmp_path, monkeypatch):
    """``prepare`` -> ``run`` -> ``status`` -> ``results`` com um app de mentira.

    Os dois pós-processadores do CSV são os extremos exatos do caso (``T = 300 -> 400`` sem fonte), escritos à mão: o
    que se mede aqui é o leitor e a comparação com ``conduction_extremes`` — não um solver.
    """
    monkeypatch.setenv(moose.COMMAND_ENV, str(stub_app(tmp_path)))
    solver = get_solver("moose", workdir=str(tmp_path))
    solver.check_environment().raise_if_missing()
    solver.prepare(SolverCase.conduction(k=1.0, source=0.0, T_left=300.0, T_right=400.0, nx=2, ny=2))
    solver.run()
    status = solver.wait(timeout=60)

    assert status.ok, status.explain()
    assert status.version == "1.2.3"
    numeros = solver.results().scalars
    assert numeros["T_max"] == 400.0 and numeros["T_min"] == 300.0
    assert numeros["erro_T_max"] == pytest.approx(0.0) and numeros["erro_T_min"] == pytest.approx(0.0)
    assert numeros["T_max_exato"] == 400.0 and numeros["T_min_exato"] == 300.0
    assert numeros["steps"] == 2


def test_a_run_that_wrote_no_csv_is_a_failure_and_not_a_convergence(tmp_path, monkeypatch):
    """Sem marcador de fim, o veredito é o do backend MATLAB: código 0 **e** o CSV escrito. Faltando o CSV, falhou."""
    monkeypatch.setenv(moose.COMMAND_ENV, str(tmp_path / "sem_saida.sh"))
    (tmp_path / "sem_saida.sh").write_text("#!/bin/sh\necho 'MOOSE Version: 1.2.3'\n", encoding="utf-8")
    (tmp_path / "sem_saida.sh").chmod(0o755)
    solver = get_solver("moose", workdir=str(tmp_path))
    solver.prepare(SolverCase.conduction(nx=2, ny=2))
    solver.run()
    status = solver.wait(timeout=60)
    assert status.state.value == "failed" and moose.CSV in status.reason


# --------------------------------------------------------------------------- o caso que roda
@pytest.mark.skipif(not PRONTO, reason="o moose-opt não está nesta máquina (nem no PATH, nem em PINNEAPPLE_MOOSE)")
def test_the_conduction_case_reproduces_the_closed_form(tmp_path):
    """O caso inteiro: o ``.i`` é escrito, o app resolve e os dois pós-processadores caem na forma fechada.

    A solução exata de ``-k T'' = 0`` com duas temperaturas prescritas é linear, e os extremos são as duas temperaturas
    prescritas. A banda é a da tolerância com que o caso é resolvido (``nl_rel_tol = 1e-12``), declarada aqui em
    kelvin, porque um pós-processador é um valor nodal e não uma integral.
    """
    solver = get_solver("moose", workdir=str(tmp_path))
    solver.check_environment().raise_if_missing()
    solver.prepare(SolverCase.conduction(k=2.0, source=0.0, T_left=300.0, T_right=400.0, nx=8, ny=8))
    solver.run()
    status = solver.wait(timeout=900)
    assert status.ok, status.explain()
    numeros = solver.results().scalars
    assert abs(numeros["erro_T_max"]) < 1e-6, numeros
    assert abs(numeros["erro_T_min"]) < 1e-6, numeros
