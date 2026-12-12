"""Multiobjective design MVP (#1840): the front, the design history, the verification, the seeds and the labels.

The study is run once per module and read from several angles. Every assertion is on a number the preset's rating
produced or on the record of the search; none of them is on a predicted value, because the evaluator is the model.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

import pinneapple_industrial as ind
from pinneapple_design.design_optimizer.pareto import compute_pareto_front


@pytest.fixture(scope="module")
def design() -> ind.DesignResult:
    return ind.design_front(ind.DesignSpec(budget=160, seed=0))


def _objectives(row: dict) -> list[float]:
    return [row["outputs"]["pump_power"], row["outputs"]["area"], -row["outputs"]["q"]]


# --------------------------------------------------------------------------------------------- the front
def test_the_front_is_feasible_and_non_dominated(design):
    assert design.status == "ok" and len(design.front) >= 10
    assert all(r["feasible"] for r in design.front)
    assert compute_pareto_front(np.array([_objectives(r) for r in design.front])).all()
    # every point satisfies the constraints on its raw numbers, not only on the record's verdict
    envelope = design.spec.envelope
    for r in design.front:
        o = r["outputs"]
        assert o["t_hot_out"] <= design.spec.t_hot_target_c + 1e-6
        assert envelope.v_tube_window_m_s[0] <= o["v_tube"] <= envelope.v_tube_window_m_s[1]
        assert o["dp_tube"] <= envelope.dp_tube_max_pa
        assert o["F"] >= envelope.F_min
        assert o["re_tube"] >= 3000 and 2e3 < o["re_shell"] < 1e6
        assert r["safety_margin"] is not None and r["safety_margin"] >= -1e-9
    # and the front is a trade-off, not one design repeated: the ranges are wide
    assert max(r["outputs"]["area"] for r in design.front) > 1.2 * min(r["outputs"]["area"] for r in design.front)
    assert max(r["outputs"]["q"] for r in design.front) > 1.1 * min(r["outputs"]["q"] for r in design.front)


def test_every_front_point_is_a_rating_of_the_model_not_a_prediction(design):
    assert all(r["fidelity"] == "model" for r in design.front)
    assert all(r["fidelity"] == "model" for r in design.history)
    # the geometry follows the preset's bundle density, so the shell is not a free variable of the search
    for r in design.front[:10]:
        d = r["design"]
        assert d["shell_id_m"] == pytest.approx(0.489 * math.sqrt(d["n_tubes"] / 200), rel=1e-12)
        assert d["baffle_spacing_m"] == pytest.approx(d["baffle_ratio"] * d["shell_id_m"], rel=1e-12)


def test_the_history_records_every_rated_design(design):
    assert len(design.history) == design.spec.budget
    assert design.n_feasible == sum(1 for r in design.history if r["feasible"])
    assert design.n_feasible < len(design.history), "the constraints have to reject something to be constraints"
    assert len(design.front) <= design.n_feasible


def test_the_objectives_are_the_three_the_issue_asks_for_and_their_ranges_are_measured(design):
    names = [o["name"] for o in design.objectives]
    assert names == ["pump_power", "area", "q"]
    senses = {o["name"]: o["sense"] for o in design.objectives}
    assert senses == {"pump_power": "min", "area": "min", "q": "max"}
    for o in design.objectives:
        values = [r["outputs"][o["name"]] for r in design.front]
        assert o["range"][0] == pytest.approx(min(values)) and o["range"][1] == pytest.approx(max(values))
    assert design.hypervolume["value"] > 0 and design.hypervolume["n_objectives"] == 3


# --------------------------------------------------------------------------------------------- verification
def test_the_picks_are_re_solved_by_the_preset_and_match_what_was_recorded(design):
    assert design.picks, "a study that finds a front has to say which designs a decision would start from"
    front_values = {(r["design"]["n_tubes"], r["design"]["tube_length"], r["design"]["baffle_ratio"],
                     r["design"]["m_cold"]) for r in design.front}
    for p in design.picks:
        key = (p["design"]["n_tubes"], p["design"]["tube_length"], p["design"]["baffle_ratio"],
               p["design"]["m_cold"])
        assert key in front_values, f"pick {p['why']} is not on the front"
        v = p["verification"]
        assert v["decision"] == "OK" and v["trust"] == "APPROVED"
        assert not v["warnings"], v["warnings"]
        # provenance travels with the verified design: versions, hardware and the date of that run
        assert v["meta"]["versions"]["numpy"] and v["meta"]["hardware"]["cpu"] and v["meta"]["date_utc"]
        # the preset re-solves to the same numbers the search recorded: the front is reproducible, not predicted
        for k, value in v["outputs"].items():
            assert value == pytest.approx(p["outputs"][k], rel=1e-12), k
    whys = {p["why"] for p in design.picks}
    assert {"cheapest to run", "smallest area", "highest duty"} <= whys


def test_the_cheapest_pick_really_is_the_cheapest_point_of_the_front(design):
    pick = next(p for p in design.picks if p["why"] == "cheapest to run")
    assert pick["outputs"]["pump_power"] == pytest.approx(
        min(r["outputs"]["pump_power"] for r in design.front), rel=1e-12)
    smallest = next(p for p in design.picks if p["why"] == "smallest area")
    assert smallest["outputs"]["area"] == pytest.approx(min(r["outputs"]["area"] for r in design.front), rel=1e-12)


# --------------------------------------------------------------------------------------------- determinism
def test_the_same_seed_gives_the_same_front():
    spec = ind.DesignSpec(budget=80, seed=5)
    a, b = ind.design_front(spec), ind.design_front(spec)
    assert len(a.front) == len(b.front) > 0
    Fa = np.array([_objectives(r) for r in a.front])
    Fb = np.array([_objectives(r) for r in b.front])
    np.testing.assert_array_equal(Fa, Fb)
    assert [r["design"] for r in a.front] == [r["design"] for r in b.front]
    assert a.hypervolume["value"] == b.hypervolume["value"]


def test_another_seed_searches_differently(design):
    other = ind.design_front(ind.DesignSpec(budget=160, seed=7))
    assert other.seed == 7
    Fa = np.array([_objectives(r) for r in design.front])
    Fb = np.array([_objectives(r) for r in other.front])
    assert Fa.shape != Fb.shape or not np.array_equal(Fa, Fb)


# --------------------------------------------------------------------------------------------- artefacts
def test_the_front_can_be_written_as_a_figure(tmp_path, design):
    path = ind.plot_front(design, str(tmp_path / "front.png"))
    with open(path, "rb") as fh:
        assert fh.read(4) == b"\x89PNG"
    assert (tmp_path / "front.png").stat().st_size > 2000


def test_to_dict_is_json_ready_and_carries_the_history(design):
    d = design.to_dict()
    text = json.dumps(d)
    assert len(text) > 1000
    assert d["label"] == "MVP" and d["validated"] is False and d["status"] == "ok"
    assert d["front"] and d["picks"] and d["variables"] and d["objectives"]
    assert d["trust"]["decision"] == design.trust.decisao
    assert len(d["history"]) == len(design.history)


def test_the_study_is_labelled_mvp_and_not_validated(design):
    assert design.label == "MVP" and design.validated is False and ind.LABEL == "MVP"
    assert design.limitations and any("not validated" in x for x in design.limitations)
    assert any("no speedup" in x for x in design.limitations)
    prose = " ".join(ind.multiobjective.__doc__.split())
    assert "MVP" in prose and "validated against a built exchanger" in prose


def test_a_design_space_outside_the_preset_is_refused():
    with pytest.raises(ValueError, match="domain"):
        ind.DesignSpec(n_tubes=(1, 5))
    with pytest.raises(ValueError, match="domain"):
        ind.DesignSpec(tube_length_m=(0.2, 6.0))
    with pytest.raises(ValueError, match="domain"):
        ind.DesignSpec(baffle_ratio=(0.001, 1.0))
    with pytest.raises(ValueError, match="n_tubes"):
        ind.DesignSpec(n_tubes=(60.0, 300.0))
    assert {q.name for q in ind.DesignSpec().quantities()} == {"n_tubes", "tube_length", "baffle_ratio", "m_cold"}
