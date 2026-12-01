"""SU2: o caso escrito dos valores, o histórico lido de volta, e a sustentação julgada contra a forma fechada."""
import math
from pathlib import Path

import pytest

from pinneapple_simulation.external_solvers import SolverCase, get_solver, solver_names, su2
from pinneapple_simulation.external_solvers.contract import COMPRESSIBLE_FLOW, CaseUnsupported

MALHA = Path.home() / "su2/testcases/cont_adj_euler/naca0012/mesh_NACA0012_inv.su2"
PRONTO = su2.find_binary() is not None and MALHA.is_file()


# --------------------------------------------------------------------------- a forma fechada
def test_the_closed_form_is_the_hand_calculation():
    """``Cl = 2*pi*alfa/sqrt(1-M^2)`` — a conta à mão, para o teste não concordar com o próprio código."""
    r = su2.thin_airfoil_cl(mach=0.5, aoa_deg=2.0)
    esperado = 2 * math.pi * math.radians(2.0) / math.sqrt(1 - 0.25)
    assert r["cl"] == pytest.approx(esperado, rel=1e-12)
    assert r["cl"] == pytest.approx(0.2533, abs=1e-3)
    assert r["in_theory_range"] == 1.0


def test_the_closed_form_says_when_it_stops_describing_the_flow():
    """Fora de M < 0,7 ou de ângulo pequeno a teoria descreve outro escoamento, e o erro deixa de ser do solver."""
    assert su2.thin_airfoil_cl(mach=0.8, aoa_deg=2.0)["in_theory_range"] == 0.0
    assert su2.thin_airfoil_cl(mach=0.5, aoa_deg=12.0)["in_theory_range"] == 0.0
    with pytest.raises(ValueError, match="Prandtl-Glauert"):
        su2.thin_airfoil_cl(mach=1.2, aoa_deg=0.0)


# --------------------------------------------------------------------------- o caso
def test_the_config_carries_the_flow_the_angle_and_the_markers_of_the_mesh():
    cfg = su2.write_config(mach=0.62, aoa_deg=3.5, mesh_name="malha.su2", iterations=800,
                           markers={"euler": "perfil", "far": "longe"})
    assert "MACH_NUMBER= 0.62" in cfg and "AOA= 3.5" in cfg and "MESH_FILENAME= malha.su2" in cfg
    assert "MARKER_EULER= ( perfil )" in cfg and "MARKER_FAR= ( longe )" in cfg
    assert "ITER= 800" in cfg and "SOLVER= EULER" in cfg
    # o esquema é o que o SU2 8 exige: sem ele o caso não começa (erro de configuração, não de física)
    assert "CONV_NUM_METHOD_FLOW= ROE" in cfg
    with pytest.raises(ValueError, match="Mach"):
        su2.write_config(mach=0.0, aoa_deg=0.0, mesh_name="m.su2")


def test_the_neutral_case_carries_the_flow_and_points_at_the_grid():
    caso = SolverCase.compressible_airfoil(mach=0.5, aoa_deg=2.0, mesh="/tmp/m.su2")
    assert caso.physics == COMPRESSIBLE_FLOW and caso.dimension == 2
    assert caso.geometry == {"mach": 0.5, "aoa_deg": 2.0} and caso.source == "/tmp/m.su2"


def test_a_case_of_the_wrong_physics_or_without_a_mesh_is_refused():
    solver = get_solver("su2")
    with pytest.raises(CaseUnsupported, match="compressible"):
        solver.prepare(SolverCase.cantilever())
    with pytest.raises(CaseUnsupported, match="mesh"):
        solver.prepare(SolverCase.compressible_airfoil(mach=0.5, aoa_deg=2.0))


def test_the_history_is_read_by_column_name_and_not_by_position():
    """``HISTORY_OUTPUT`` muda a ordem das colunas; ler por posição daria outro número sem erro nenhum."""
    texto = ('"Time_Iter","Inner_Iter","rms[Rho]","CD","CL"\n'
             "0,0,-1.2,0.9,0.2\n0,7,-5.1,0.0015,0.2723\n")
    caminho = Path("/tmp/_su2_history.csv")
    caminho.write_text(texto, encoding="utf-8")
    lido = su2.read_history(caminho)
    assert lido["CL"] == pytest.approx(0.2723) and lido["CD"] == pytest.approx(0.0015)
    assert lido["iterations"] == 7.0


def test_the_backend_is_registered_under_its_own_name():
    assert "su2" in solver_names()


# --------------------------------------------------------------------------- o caso que roda
@pytest.mark.skipif(not PRONTO, reason="o binário do SU2 e a malha do NACA 0012 não estão nesta máquina")
def test_the_euler_case_reproduces_thin_airfoil_lift(tmp_path):
    """O caso inteiro: o ``.cfg`` é escrito, o ``SU2_CFD`` roda e o ``CL`` cai perto da forma fechada.

    A banda é de 15 % e a teoria é **limite inferior** (ela ignora a espessura): a malha do NACA 0012 mede 7,5 %
    acima. O ``CD`` tem de ser quase zero — em 2-D uma solução de Euler não tem arrasto, então o que aparece ali é
    dissipação numérica, e um ``CD`` grande com ``CL`` plausível é o solver se enganando.
    """
    caso = SolverCase.compressible_airfoil(mach=0.5, aoa_deg=2.0, mesh=str(MALHA))
    solver = get_solver("su2", workdir=str(tmp_path))
    solver.check_environment().raise_if_missing()
    solver.prepare(caso)
    solver.run()
    status = solver.wait(timeout=900)
    assert status.ok, status.explain()
    numeros = solver.results().scalars
    assert numeros["erro_cl_pct"] < 15.0, numeros
    assert numeros["CD"] < 0.05, numeros
    assert numeros["referencia_na_faixa"] == 1.0
