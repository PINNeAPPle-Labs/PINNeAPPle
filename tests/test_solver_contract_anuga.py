"""ANUGA behind the solver contract: the case it writes, and two answers that are known without a simulation."""
import json

import numpy as np
import pytest

from pinneapple_simulation.external_solvers import (
    CaseUnsupported,
    SolverCase,
    SolverState,
    get_solver,
)
from pinneapple_simulation.external_solvers.anuga_flood import DECK, TERRAIN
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


# --------------------------------------------------------------------------------------- with ANUGA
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
