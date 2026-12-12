import numpy as np
import pytest

from pinneapple_simulation.external_solvers.lsdyna import check_trajectory, run_case


def test_deformed_coordinates():
    x = np.zeros((2, 3))
    u = np.ones((2, 2, 3))
    np.testing.assert_array_equal(check_trajectory([0, 1], x, u), u)

def test_invalid_time():
    with pytest.raises(ValueError):
        check_trajectory([1, 0], np.zeros((2, 3)), np.zeros((2, 2, 3)))

def test_missing_executable(tmp_path):
    deck = tmp_path / "case.k"
    deck.write_text("*KEYWORD\n*END\n")
    with pytest.raises(FileNotFoundError):
        run_case(deck, str(tmp_path / "missing"))


@pytest.mark.parametrize("ncpu", [0, -1, True, 1.5])
def test_invalid_cpu(tmp_path, ncpu):
    deck = tmp_path / "case.k"
    deck.write_text("*KEYWORD\n*END\n")
    with pytest.raises(ValueError):
        run_case(deck, "missing", ncpu=ncpu)


@pytest.mark.parametrize("timeout", [0, -1, True, float("nan"), float("inf")])
def test_invalid_timeout(tmp_path, timeout):
    deck = tmp_path / "case.k"
    deck.write_text("*KEYWORD\n*END\n")
    with pytest.raises(ValueError):
        run_case(deck, "missing", timeout=timeout)


def test_stale_split_output(tmp_path, monkeypatch):
    import shutil
    deck = tmp_path / "case.k"
    deck.write_text("*KEYWORD\n*END\n")
    (tmp_path / "d3plot01").write_bytes(b"old")
    monkeypatch.setattr(shutil, "which", lambda _: "/fake/solver")
    with pytest.raises(FileExistsError):
        run_case(deck, "solver")


def test_empty_solver_output(tmp_path, monkeypatch):
    import shutil
    import subprocess
    deck = tmp_path / "case.k"
    deck.write_text("*KEYWORD\n*END\n")
    monkeypatch.setattr(shutil, "which", lambda _: "/fake/solver")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: (tmp_path / "d3plot").touch())
    with pytest.raises(RuntimeError):
        run_case(deck, "solver")


def test_invalid_units(tmp_path):
    from pinneapple_simulation.external_solvers.lsdyna import export_dataset
    with pytest.raises(ValueError):
        export_dataset("missing", tmp_path / "dataset", units={"length": "", "time": "s", "mass": "kg"})
    assert not (tmp_path / "dataset").exists()


def test_lsdyna_registry(tmp_path):
    from pinneapple_simulation.external_solvers import LSDynaBackend, get_solver
    assert isinstance(get_solver("lsdyna", workdir=tmp_path), LSDynaBackend)


def test_lsdyna_prepare_staged_deck(tmp_path):
    from pinneapple_simulation.external_solvers import SolverCase, get_solver
    deck = tmp_path / "case.k"
    deck.write_text("*KEYWORD\n*END\n")
    solver = get_solver("lsdyna", workdir=tmp_path)
    assert solver.prepare(SolverCase.case_directory(deck, ncpu=2)) == tmp_path


def test_lsdyna_reject_stale_run(tmp_path):
    from pinneapple_simulation.external_solvers import CaseUnsupported, SolverCase, get_solver
    deck = tmp_path / "case.k"
    deck.write_text("*KEYWORD\n*END\n")
    (tmp_path / "d3plot01").touch()
    solver = get_solver("lsdyna", workdir=tmp_path)
    with pytest.raises(CaseUnsupported):
        solver.prepare(SolverCase.case_directory(deck))


@pytest.mark.parametrize("log,code,expected", [
    ("Normal termination", 0, "converged"),
    ("negative volume", 1, "diverged"),
    ("", 0, "failed"),
    ("Normal termination", 1, "failed"),
])
def test_lsdyna_contract_status(tmp_path, log, code, expected):
    from pinneapple_simulation.external_solvers import RunHandle, get_solver
    solver = get_solver("lsdyna", workdir=tmp_path)
    solver.log_path.write_text(log)
    (tmp_path / "d3plot").write_bytes(b"fixture")
    handle = RunHandle.new("lsdyna", tmp_path, log_path=solver.log_path)
    assert solver._classify(handle, code).state.value == expected
