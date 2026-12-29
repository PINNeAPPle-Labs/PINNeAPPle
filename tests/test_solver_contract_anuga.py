"""ANUGA behind the solver contract: the case it writes, and two answers that are known without a simulation."""
import json
import subprocess

import numpy as np
import pytest

from pinneapple_simulation.external_solvers import (
    CaseUnsupported,
    RunUnusable,
    SolverCase,
    SolverError,
    SolverState,
    get_solver,
)
from pinneapple_simulation.external_solvers.anuga_flood import (
    DECK,
    DONE,
    RESULT,
    SCRIPT,
    TERRAIN,
    check_result,
)
from pinneapple_simulation.external_solvers.contract import SHALLOW_WATER


def _uneven_ground():
    """Waves, and a hill that stays above a water level of 1 m. Rows along y, columns along x."""
    x, y = np.meshgrid(np.linspace(0, 100, 51), np.linspace(0, 50, 26))
    return 0.3 * np.sin(x / 7) * np.cos(y / 5) + 1.5 * np.exp(-((x - 50) ** 2 + (y - 25) ** 2) / 60)


def _case(boundary_conditions=(), **parameters):
    return SolverCase(physics=SHALLOW_WATER, dimension=2, geometry={"length": 100.0, "width": 50.0},
                      mesh={"nx": 20, "ny": 10}, material={"manning": 0.03},
                      boundary_conditions=list(boundary_conditions),
                      parameters={"elevation": _uneven_ground(), "duration_s": 600.0, **parameters})


def _run(tmp_path, case):
    pytest.importorskip("anuga")
    solver = get_solver("anuga", workdir=tmp_path)
    assert solver.check_environment().ok
    solver.prepare(case)
    solver.run()
    status = solver.wait(timeout=300)
    assert status.state is SolverState.CONVERGED, status.explain()
    return solver.results()


# --------------------------------------------------------------------------------------- without ANUGA
def test_prepare_writes_a_case_that_can_be_read(tmp_path):
    tide = [[0, 0.5], [300, 1.0]]
    solver = get_solver("anuga", workdir=tmp_path)
    solver.prepare(_case([{"where": "right", "type": "tide", "stage": tide}], rain_mm_h=50.0))
    deck = json.loads((tmp_path / DECK).read_text(encoding="utf-8"))
    assert deck["rain_mm_h"] == [[0.0, 50.0]] and deck["tide"] == {"right": tide}
    assert np.array_equal(np.load(tmp_path / TERRAIN), _uneven_ground())


@pytest.mark.parametrize("change", [{"rain_mm_h": -1.0}, {"rain_mm_h": [[60, 10.0]]}, {"rain_mm_h": float("nan")},
                                    {"duration_s": 0.0}, {"elevation": [[0.0, float("nan")], [0.0, 0.0]]}])
def test_a_case_that_makes_no_sense_is_refused_before_the_run(tmp_path, change):
    with pytest.raises(CaseUnsupported):
        get_solver("anuga", workdir=tmp_path).prepare(_case(**change))


def test_an_unknown_side_and_another_physics_are_refused(tmp_path):
    solver = get_solver("anuga", workdir=tmp_path)
    with pytest.raises(CaseUnsupported):
        solver.prepare(_case([{"where": "north", "type": "wall"}]))
    with pytest.raises(CaseUnsupported):
        solver.prepare(SolverCase.cantilever())


@pytest.mark.parametrize("where, name, value", [
    ("parameters", "stage", float("nan")), ("parameters", "stage", True), ("parameters", "duration_s", float("inf")),
    ("parameters", "output_every_s", float("nan")), ("parameters", "rain_mm_h", [[0, 1.0], [float("nan"), 2.0]]),
    ("geometry", "length", float("inf")), ("geometry", "width", -1.0), ("material", "manning", -0.01),
    ("material", "manning", float("nan")), ("mesh", "nx", float("inf")), ("mesh", "nx", 2.9), ("mesh", "ny", True),
    ("mesh", "ny", 0), ("geometry", "length", 10**400)])
def test_a_parameter_is_refused_and_not_converted(tmp_path, where, name, value):
    case = _case()
    getattr(case, where)[name] = value
    with pytest.raises(CaseUnsupported):
        get_solver("anuga", workdir=tmp_path).prepare(case)
    assert not (tmp_path / DECK).exists()


def test_a_side_with_two_conditions_is_refused(tmp_path):
    sides = [{"where": "left", "type": "tide", "stage": 1.0}, {"where": "left", "type": "wall"}]
    with pytest.raises(CaseUnsupported, match="more than one"):
        get_solver("anuga", workdir=tmp_path).prepare(_case(sides))


def _result(**change):
    return {"x": np.zeros(4), "y": np.zeros(4), "elevation": np.zeros(4), "max_depth": np.zeros(4), "time": [0.0, 60.0],
            "volume": [0.0, 0.0], "depth": np.zeros((2, 4)), "rain_volume": 0.0, **change}


@pytest.mark.parametrize("change", [{"depth": np.full((2, 4), np.nan)}, {"depth": np.zeros((1, 4))},
                                    {"time": [0.0, 30.0]}, {"rain_volume": float("inf")}])
def test_a_result_that_is_not_valid_is_an_error(change):
    check_result(_result(), [0.0, 60.0], 4)
    with pytest.raises(RuntimeError, match="not valid"):
        check_result(_result(**change), [0.0, 60.0], 4)


def _prepare_stand_in(solver, body):
    """Prepare a case and put a script that needs no ANUGA in the place of the real one."""
    solver.prepare(_case())
    (solver.workdir / SCRIPT).write_text(body, encoding="utf-8")


FINISHES = f"open({RESULT!r}, 'w').close()\nprint({DONE!r})\n"


def test_a_relative_workdir_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    solver = get_solver("anuga", workdir="my_run")
    _prepare_stand_in(solver, FINISHES)
    solver.run()
    status = solver.wait(timeout=60)
    assert status.state is SolverState.CONVERGED, status.explain()


def test_preparing_again_forgets_the_finished_run(tmp_path):
    solver = get_solver("anuga", workdir=tmp_path)
    _prepare_stand_in(solver, FINISHES)
    solver.run()
    assert solver.wait(timeout=60).state is SolverState.CONVERGED
    with pytest.raises(CaseUnsupported):                                   # a refused case leaves the old run alone
        solver.prepare(_case(stage=float("nan")))
    assert solver.status().state is SolverState.CONVERGED and (tmp_path / RESULT).exists()
    solver.prepare(_case())
    assert solver.status().state is SolverState.QUEUED
    with pytest.raises(RunUnusable):
        solver.results()


def test_preparing_during_a_run_is_refused(tmp_path):
    solver = get_solver("anuga", workdir=tmp_path)
    _prepare_stand_in(solver, "import time\ntime.sleep(60)\n")
    solver.run()
    try:
        with pytest.raises(SolverError, match="cancel"):
            solver.prepare(_case())
        assert solver.status().state is SolverState.RUNNING
    finally:
        solver.cancel()
    solver.prepare(_case())
    assert solver.status().state is SolverState.QUEUED


@pytest.mark.parametrize("version, code, missing", [("4.1.9", 0, "ANUGA version"), ("4.2.0", 1, "anuga")])
def test_an_old_or_broken_anuga_is_reported(tmp_path, monkeypatch, version, code, missing):
    monkeypatch.setattr("importlib.metadata.version", lambda name: version)
    monkeypatch.setattr("subprocess.run", lambda argv, **kw: subprocess.CompletedProcess(argv, code, "", "ImportError: x"))
    report = get_solver("anuga", workdir=tmp_path).check_environment()
    assert not report.ok and [r.name for r in report.requirements if not r.ok] == [missing]


# --------------------------------------------------------------------------------------- with ANUGA
def test_a_relative_workdir_and_a_second_case_with_anuga(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert _run("my_run", _case(stage=1.0, duration_s=60.0)).scalars["last_time"] == 60.0


def test_the_deepest_water_includes_the_changes_of_the_rain(tmp_path):
    result = _run(tmp_path, _case(rain_mm_h=[[0, 50.0], [300, 0.0]], output_every_s=600.0))
    more = result.fields["max_depth"] - result.fields["depth_history"].max(axis=1)
    assert more.min() >= 0 and more.max() > 1e-4


def test_still_water_over_an_uneven_bed_stays_still(tmp_path):
    result = _run(tmp_path, _case(stage=1.0))
    history = result.fields["depth_history"]
    assert (history[:, 0] == 0).any() and (history[:, 0] > 0).any()        # the hill is dry, the rest is a lake
    assert np.abs(history - history[:, :1]).max() < 1e-10
    assert result.scalars["final_discharge"] < 1e-10


def test_the_volume_of_the_rain_is_conserved(tmp_path):
    """50 mm/h for 5 minutes and 20 mm/h for 3 on 100 m x 50 m, then it stops: 25.833 m3, all still there."""
    result = _run(tmp_path, _case(rain_mm_h=[[0, 50.0], [300, 20.0], [480, 0.0]], output_every_s=250.0))
    expected = (50.0 * 300 + 20.0 * 180) / 3.6e6 * 100 * 50
    assert result.scalars["final_volume"] == pytest.approx(expected, rel=1e-9)
    assert abs(result.scalars["volume_error"]) < 1e-8
    assert result.coords["time"].tolist() == [0.0, 250.0, 500.0, 600.0]


def test_a_rising_tide_enters_and_is_accounted_for(tmp_path):
    case = _case([{"where": "right", "type": "tide", "stage": [[0, 0.5], [300, 1.0]]}], stage=0.5, elevation=0.0,
                 duration_s=1200.0)
    result = _run(tmp_path, case)
    assert result.fields["depth"].mean() == pytest.approx(1.0, abs=0.02)
    assert result.scalars["boundary_volume"] > 0 and abs(result.scalars["volume_error"]) < 1e-6


def test_a_run_that_is_cancelled_says_so(tmp_path):
    pytest.importorskip("anuga")
    solver = get_solver("anuga", workdir=tmp_path)
    solver.prepare(_case(rain_mm_h=50.0, duration_s=1e6))
    solver.run()
    assert solver.cancel().state is SolverState.CANCELLED
