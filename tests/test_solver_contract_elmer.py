"""Elmer: o caso escrito dos valores, a malha numerada como o ``.sif`` a cita, o dump lido e o veredito de ambiente.

O que estes testes **não** fazem: rodar o Elmer. O binário não está nesta máquina (e não há Docker nela), então o
teste de ponta a ponta usa um ``ElmerSolver`` de mentira — um script que escreve o dump no formato documentado e a
linha ``ALL DONE``. Ele exercita o caminho ``prepare`` -> ``run`` -> ``status`` -> ``results``; **não** mede física: os
números que ele devolve são escritos por ele mesmo, e o ``erro_max`` que o teste confere é o do leitor contra
``conduction_profile``, não o de um solver. A corrida de verdade é o último teste, e ele é pulado onde não há binário.
"""
from pathlib import Path

import pytest

from pinneapple_simulation.external_solvers import SolverCase, elmer, get_solver, solver_names
from pinneapple_simulation.external_solvers.contract import (
    HEAT_TRANSFER,
    CaseUnsupported,
    SolverUnavailable,
)

PRONTO = elmer.find_binary() is not None or bool(elmer.command())


def blocks(text: str) -> dict[str, dict[str, str]]:
    """O ``.sif`` como ``{"Solver 1": {"Equation": '"Heat Equation"', ...}}``, lido pelo cabeçalho de cada bloco."""
    out: dict[str, dict[str, str]] = {}
    atual: dict[str, str] | None = None
    for line in text.splitlines():
        crua = line.strip()
        if not crua or crua.startswith("!") or crua.startswith("Check Keywords"):
            continue
        if crua == "End":
            atual = None
            continue
        if not line.startswith(" ") and not crua.startswith("$"):
            atual = out.setdefault(crua, {})
            continue
        if atual is not None and "=" in crua:
            chave, _, valor = crua.partition("=")
            atual[chave.strip()] = valor.strip()
    return out


def stub_solver(tmp_path: Path, *, values: tuple[float, ...] = (300.0, 350.0, 400.0), end: str = "ALL DONE",
                dump: bool = True) -> Path:
    """Um ``ElmerSolver`` de mentira: escreve o dump do ``SaveLine`` e o marcador de fim. Não resolve nada."""
    xs = [i / (len(values) - 1) for i in range(len(values))]
    linhas = "".join(f"   1   {i + 1}   1  {x:.6E}  5.000000E-01  0.000000E+00  {v:.6E}\n"
                     for i, (x, v) in enumerate(zip(xs, values, strict=True)))
    corpo = f"cat > {elmer.LINE_DUMP} <<'FIM'\n{linhas}FIM\n" if dump else ""
    script = tmp_path / "fake_elmer.sh"
    script.write_text("#!/bin/sh\n"
                      "echo 'ELMER SOLVER (v 26.2) STARTED AT: 2026-12-10'\n"
                      + corpo + f"echo '{end}'\n", encoding="utf-8")
    script.chmod(0o755)
    return script


# --------------------------------------------------------------------------- o que o .sif carrega
def test_the_sif_carries_the_case_values_in_every_block(tmp_path):
    """Cada número do ``.sif`` vem do caso: a condutividade, a fonte, as duas temperaturas, a linha amostrada."""
    solver = get_solver("elmer", workdir=str(tmp_path))
    caso = SolverCase.conduction(L=2.0, H=1.0, k=3.5, source=120.0, T_left=310.0, T_right=420.0, nx=8, ny=4)
    solver.prepare(caso)
    parsed = blocks((tmp_path / elmer.SIF).read_text(encoding="utf-8"))

    assert parsed["Material 1"]["Heat Conductivity"] == "3.5"
    assert parsed["Body Force 1"]["Heat Source"] == "120.0"
    assert parsed["Solver 1"]["Procedure"] == '"HeatSolve" "HeatSolver"'
    assert parsed["Boundary Condition 1"]["Name"] == '"left"'
    assert parsed["Boundary Condition 1"]["Temperature"] == "Real 310.0"
    assert parsed["Boundary Condition 2"]["Name"] == '"right"'
    assert parsed["Boundary Condition 2"]["Temperature"] == "Real 420.0"
    # a linha amostrada é a meia-altura do caso, e as divisões são a resolução da malha em x
    assert parsed["Solver 2"]["Polyline Coordinates(2,3)"] == "0.0 0.5 0.0 2.0 0.5 0.0"
    assert parsed["Solver 2"]["Polyline Divisions(1)"] == "8"
    # a malha é lida da pasta que o backend escreve ao lado do .sif
    assert f'Mesh DB "." "{elmer.MESH_DIR}"' in (tmp_path / elmer.SIF).read_text(encoding="utf-8")


def test_the_elasticity_case_turns_the_uniform_load_into_a_body_force(tmp_path):
    """``q`` N/m sobre a profundidade ``h`` é ``q/h`` como força de corpo, e o engaste vai para a fronteira 1."""
    solver = get_solver("elmer", workdir=str(tmp_path))
    solver.prepare(SolverCase.plane_cantilever(L=1.0, h=0.2, E=70e9, nu=0.33, q=150.0, nx=10, ny=2))
    parsed = blocks((tmp_path / elmer.SIF).read_text(encoding="utf-8"))

    assert parsed["Material 1"]["Youngs Modulus"] == "70000000000.0"
    assert parsed["Material 1"]["Poisson Ratio"] == "0.33"
    assert parsed["Body Force 1"]["Stress Bodyforce 1"] == "0.0"
    assert parsed["Body Force 1"]["Stress Bodyforce 2"] == "-750.0"          # 150 N/m / 0.2 m, para baixo
    assert parsed["Solver 1"]["Variable"] == "-dofs 2 Displacement"
    assert parsed["Boundary Condition 1"]["Target Boundaries(1)"] == "1"
    assert parsed["Boundary Condition 1"]["Displacement 1"] == "Real 0.0"
    assert parsed["Boundary Condition 1"]["Displacement 2"] == "Real 0.0"


def test_the_mesh_numbers_the_boundaries_the_sif_targets(tmp_path):
    """A malha e o ``.sif`` têm de concordar na numeração: fronteira 1 é ``x`` mínimo, 2 é ``x`` máximo, e assim por diante."""
    solver = get_solver("elmer", workdir=str(tmp_path))
    solver.prepare(SolverCase.conduction(L=1.0, H=1.0, nx=3, ny=2))
    mesh = tmp_path / elmer.MESH_DIR
    header = (mesh / "mesh.header").read_text().split()
    # (3+1)(2+1) nós; 6 quadriláteros e 2*2+2*3 = 10 segmentos de fronteira, que contam como elementos no header
    assert header[0] == "12" and header[1] == "16" and header[2] == "10"

    nos = {int(ln.split()[0]): (float(ln.split()[2]), float(ln.split()[3]))
           for ln in (mesh / "mesh.nodes").read_text().splitlines() if ln.strip()}
    corpo = [ln.split() for ln in (mesh / "mesh.elements").read_text().splitlines()
             if ln.strip() and ln.split()[2] == "404"]
    assert len(corpo) == 6 and all(int(linha[1]) == 1 for linha in corpo)

    fronteiras: dict[int, set[float]] = {}
    for line in (mesh / "mesh.boundary").read_text().splitlines():
        if not line.strip():
            continue
        campos = line.split()
        lado = int(campos[1])
        for no in campos[5:]:
            x, y = nos[int(no)]
            fronteiras.setdefault(lado, set()).add(x if lado in (1, 2) else y)
    assert fronteiras[1] == {0.0} and fronteiras[2] == {1.0}
    assert fronteiras[3] == {0.0} and fronteiras[4] == {1.0}
    # e os nomes que o .sif usa são os da malha
    nomes = (mesh / "mesh.names").read_text()
    assert "$ left = 1" in nomes and "$ top = 4" in nomes


def test_a_case_the_backend_does_not_run_is_refused(tmp_path):
    solver = get_solver("elmer", workdir=str(tmp_path))
    with pytest.raises(CaseUnsupported, match="2-D"):
        solver.prepare(SolverCase.cantilever())
    with pytest.raises(CaseUnsupported, match="prescribed temperature"):
        solver.prepare(SolverCase(physics=HEAT_TRANSFER, dimension=2, geometry={"L": 1.0, "H": 1.0},
                                  material={"k": 1.0}, mesh={"nx": 4, "ny": 4}))


# --------------------------------------------------------------------------- o dump lido de volta
def test_the_reader_parses_the_documented_saveline_format(tmp_path):
    """O formato é o documentado (três colunas inteiras, ``x y z``, depois os campos), e as colunas saem por nome."""
    caminho = tmp_path / "dump.dat"
    caminho.write_text("   1   1   1  0.000000E+00  5.000000E-01  0.000000E+00  3.000000E+02\n"
                       "   1   2   1  5.000000E-01  5.000000E-01  0.000000E+00  3.500000E+02\n", encoding="utf-8")
    lido = elmer.read_line_dump(caminho, names=("T",), expect={"y": 0.5, "z": 0.0})
    assert lido["x"] == [0.0, 0.5] and lido["y"] == [0.5, 0.5] and lido["T"] == [300.0, 350.0]


def test_the_reader_refuses_a_dump_whose_columns_moved(tmp_path):
    """Ler a coluna errada em silêncio daria um resultado errado com cara de medido: o leitor recusa, e diz por quê."""
    caminho = tmp_path / "dump.dat"
    caminho.write_text("   1   1   1  0.000000E+00  5.000000E-01  0.000000E+00  3.000000E+02\n", encoding="utf-8")
    with pytest.raises(ValueError, match="colunas"):
        elmer.read_line_dump(caminho, names=("T", "U_x"))
    with pytest.raises(ValueError, match="coluna y"):
        elmer.read_line_dump(caminho, names=("T",), expect={"y": 0.4})


# --------------------------------------------------------------------------- o veredito de ambiente
def test_the_environment_verdict_says_what_is_missing_and_where_the_binary_lives(tmp_path, monkeypatch):
    monkeypatch.delenv(elmer.COMMAND_ENV, raising=False)
    monkeypatch.setattr(elmer, "find_binary", lambda name=elmer.BINARY: None)
    solver = get_solver("elmer", workdir=str(tmp_path))
    report = solver.check_environment()

    assert not report.ok and not report.missing[0].ok
    fix = report.missing[0].fix
    assert elmer.IMAGE in fix and f"{elmer.IMAGE_BIN}/{elmer.BINARY}" in fix and elmer.COMMAND_ENV in fix
    assert "Elmer version" in report.explain()
    with pytest.raises(SolverUnavailable, match="ElmerSolver"):
        report.raise_if_missing()


def test_the_environment_verdict_accepts_a_command_line_and_fills_the_run_directory(tmp_path, monkeypatch):
    """A rota do contentor passa pelo contrato: ``PINNEAPPLE_ELMER`` é uma linha, e ``{workdir}`` vira o caso em disco."""
    monkeypatch.setenv(elmer.COMMAND_ENV,
                       f"docker run --rm -v {elmer.WORKDIR_TOKEN}:/case -w /case {elmer.IMAGE} "
                       f"{elmer.IMAGE_BIN}/{elmer.BINARY}")
    solver = get_solver("elmer", workdir=str(tmp_path))
    assert solver.check_environment().ok
    argv = elmer.command(workdir=tmp_path)
    assert argv[:4] == ["docker", "run", "--rm", "-v"] and f"{tmp_path}:/case" in argv
    assert argv[-1] == f"{elmer.IMAGE_BIN}/{elmer.BINARY}"


def test_the_verdict_never_raises_even_when_the_probe_does(tmp_path, monkeypatch):
    """A regra do contrato: uma sondagem que estoura vira um requisito ausente com o erro, nunca uma exceção."""
    def explode(**_: object) -> list[str]:
        raise RuntimeError("o ambiente explodiu")

    monkeypatch.setattr(elmer, "command", explode)
    report = get_solver("elmer", workdir=str(tmp_path)).check_environment()
    assert not report.ok and "o ambiente explodiu" in report.missing[0].detail


def test_the_backend_is_registered_under_its_own_name():
    assert "elmer" in solver_names()


# --------------------------------------------------------------------------- o caminho inteiro, com um solver de mentira
def test_the_pipeline_reports_the_field_and_the_closed_form_error(tmp_path, monkeypatch):
    """``prepare`` -> ``run`` -> ``status`` -> ``results`` com um ``ElmerSolver`` de mentira.

    Os três valores do dump são a solução exata do caso (``T = 300 + 100 x``, escrita à mão), então o que se mede aqui
    é o leitor e a comparação com ``conduction_profile`` — não um solver.
    """
    monkeypatch.setenv(elmer.COMMAND_ENV, str(stub_solver(tmp_path)))
    solver = get_solver("elmer", workdir=str(tmp_path))
    solver.check_environment().raise_if_missing()
    solver.prepare(SolverCase.conduction(k=1.0, source=0.0, T_left=300.0, T_right=400.0, nx=2, ny=2))
    solver.run()
    status = solver.wait(timeout=60)

    assert status.ok, status.explain()
    assert status.version == "26.2"
    resultado = solver.results()
    assert resultado.backend == "elmer" and resultado.version == "26.2"
    assert resultado.fields["T"].tolist() == [300.0, 350.0, 400.0]
    assert resultado.scalars["erro_max"] == pytest.approx(0.0, abs=1e-9)
    assert resultado.scalars["T_min"] == 300.0 and resultado.scalars["T_max"] == 400.0
    assert resultado.provenance["reference"] == "conduction_profile"


def test_a_run_that_never_wrote_its_dump_is_a_failure_and_not_a_convergence(tmp_path, monkeypatch):
    monkeypatch.setenv(elmer.COMMAND_ENV, str(stub_solver(tmp_path, dump=False)))
    solver = get_solver("elmer", workdir=str(tmp_path))
    solver.prepare(SolverCase.conduction(nx=2, ny=2))
    solver.run()
    status = solver.wait(timeout=60)
    assert status.state.value == "failed" and elmer.LINE_DUMP in status.reason


# --------------------------------------------------------------------------- o caso que roda
@pytest.mark.skipif(not PRONTO, reason="o ElmerSolver não está nesta máquina (nem por PATH, nem por ELMER_HOME)")
def test_the_conduction_case_reproduces_the_closed_form(tmp_path):
    """O caso inteiro: o ``.sif`` e a malha são escritos, o Elmer resolve e o perfil cai na forma fechada.

    A solução exata de ``-k T'' = 0`` com duas temperaturas prescritas é linear, e um espaço de elementos lineares a
    reproduz exatamente: o erro de uma rodada correta é o da tolerância do sistema linear, não o da discretização. A
    banda de 0,5 % da faixa é declarada folgada de propósito — este backend não declara a tolerância linear do solver,
    e uma banda apertada seria uma promessa que ninguém mediu.
    """
    caso = SolverCase.conduction(L=1.0, H=1.0, k=2.0, source=0.0, T_left=300.0, T_right=400.0, nx=16, ny=16)
    solver = get_solver("elmer", workdir=str(tmp_path))
    solver.check_environment().raise_if_missing()
    solver.prepare(caso)
    solver.run()
    status = solver.wait(timeout=900)
    assert status.ok, status.explain()
    numeros = solver.results().scalars
    assert numeros["erro_pct"] < 0.5, numeros
