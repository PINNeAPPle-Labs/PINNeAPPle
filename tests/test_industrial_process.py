"""Process optimisation MVP (#1836): the measured numbers, the rejection, the determinism and the labels.

Every assertion here is on a number the preset's own rating produced. The study is run once per session (the scan
and the scenarios are the expensive part) and the tests read it from different angles, so a failure says which claim
broke instead of timing out.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

import pinneapple_industrial as ind
from pinneapple_design.design_optimizer.pareto import compute_pareto_front


@pytest.fixture(scope="module")
def study() -> ind.ProcessResult:
    return ind.optimize_process()


# --------------------------------------------------------------------------------------------- the numbers
def test_the_optimiser_beats_the_baseline_under_the_same_conditions(study):
    """Same model, same supply temperature, same geometry: only the cooling-water flow differs."""
    assert study.status == "ok" and study.gain is not None
    baseline, optimum = study.baseline, study.optimum
    assert optimum is not None
    # the two points are ratings of the same model at the same scenario
    assert baseline["flow_kg_s"] == study.spec.baseline_flow_kg_s
    assert study.spec.envelope.flow_kg_s[0] <= optimum["flow_kg_s"] <= study.spec.envelope.flow_kg_s[1]
    re_baseline = ind.operating_point(study.spec, baseline["flow_kg_s"])
    re_optimum = ind.operating_point(study.spec, optimum["flow_kg_s"])
    assert re_baseline["pump_power_w"] == pytest.approx(baseline["pump_power_w"], rel=1e-12)
    assert re_optimum["pump_power_w"] == pytest.approx(optimum["pump_power_w"], rel=1e-12)
    # the claim: strictly less pumping power, and both points legal operating points
    assert study.gain["relative"] < 0
    assert optimum["pump_power_w"] < baseline["pump_power_w"]
    assert study.gain["absolute"] == pytest.approx(optimum["pump_power_w"] - baseline["pump_power_w"])
    assert baseline["feasible"] and optimum["feasible"]


def test_every_constraint_holds_at_the_optimum_and_the_spec_is_what_binds(study):
    """The stated limits, checked against the raw numbers instead of the record's own verdict."""
    o = study.optimum
    assert o["t_hot_out_c"] <= study.spec.t_hot_target_c + 1e-6
    lo, hi = study.spec.envelope.v_tube_window_m_s
    assert lo <= o["v_tube_m_s"] <= hi
    assert o["dp_tube_pa"] <= study.spec.envelope.dp_tube_max_pa
    assert o["F"] >= study.spec.envelope.F_min
    assert o["re_tube"] >= 3000 and 2e3 < o["re_shell"] < 1e6
    # the return-temperature spec is the active constraint: the cheapest feasible point sits on it
    temp = next(c for c in o["constraints"] if c["constraint"] == "t_hot_out")
    assert abs(temp["margin_rel"]) < 1e-6 and temp["holds"]
    # and no cheaper point exists: less water means a warmer return
    cheaper = ind.operating_point(study.spec, o["flow_kg_s"] * 0.95)
    assert cheaper["pump_power_w"] < o["pump_power_w"]
    assert cheaper["t_hot_out_c"] > study.spec.t_hot_target_c


def test_an_independent_scan_confirms_the_optimum(study):
    """A gradient-free grid of the whole envelope is the benchmark the constrained optimiser has to meet."""
    b = study.benchmark
    assert b["n_grid"] > 100 and b["n_feasible"] > 0
    assert b["optimizer_power_w"] <= b["grid_best_power_w"] * (1 + 1e-9), "the grid beat the optimiser"
    assert b["gap_rel"] is not None and b["gap_rel"] <= 0
    # the gain is far larger than the grid resolution, so it is not a discretisation artefact
    assert abs(study.gain["relative"]) > 20 * abs(b["gap_rel"])


def test_the_pareto_record_holds_only_feasible_non_dominated_points(study):
    front = study.pareto
    assert len(front) >= 5
    assert all(r["feasible"] for r in front)
    F = np.array([[r["pump_power_w"], r["t_hot_out_c"]] for r in front])
    assert compute_pareto_front(F).all(), "a recorded front point is dominated"
    # the record is the cost of margin: it starts at the cheapest feasible point and buys a colder return
    assert front[0]["pump_power_w"] == pytest.approx(study.optimum["pump_power_w"], rel=5e-3)
    assert front[-1]["pump_power_w"] > front[0]["pump_power_w"]
    assert front[-1]["t_hot_out_c"] < front[0]["t_hot_out_c"]


def test_the_winner_is_re_solved_by_the_preset_with_its_checks(study):
    v = study.verification
    assert v is not None and v["decision"] == "OK" and v["trust"] == "APPROVED"
    assert v["fidelity"] == "solver"
    assert v["outputs"]["t_hot_out"] == pytest.approx(study.optimum["t_hot_out_c"], rel=1e-12)
    assert v["outputs"]["dp_tube"] == pytest.approx(study.optimum["dp_tube_pa"], rel=1e-12)
    names = {c["name"] for c in v["checks"]}
    assert any("epsilon-NTU" in n for n in names) and any("Kern range" in n for n in names)
    assert not v["warnings"], v["warnings"]
    # provenance travels with the verified number: versions, hardware and the date of that run
    assert v["meta"]["versions"]["numpy"] and v["meta"]["hardware"]["cpu"] and v["meta"]["date_utc"]


def test_the_uncertainty_statement_is_measured_not_asserted(study):
    u = study.uncertainty
    assert u["statement"] and u["numerical"]["gap_rel"] is not None
    scenarios = u["supply_temperature"]
    assert [s["supply_c"] for s in scenarios] == [27.0, 29.0, 31.0, 33.0]
    nominal = next(s for s in scenarios if s["supply_c"] == study.spec.envelope.t_cold_in_c)
    assert nominal["feasible"]
    # the nominal scenario is the study itself: same flow, same pumping power
    assert nominal["flow_kg_s"] == pytest.approx(study.optimum["flow_kg_s"], rel=1e-9)
    assert nominal["gain_vs_baseline"] == pytest.approx(study.gain["relative"], rel=1e-9)
    # colder supply water means less flow is needed; the gain is not a property of one afternoon
    feasible = [s for s in scenarios if s["feasible"]]
    assert min(s["flow_kg_s"] for s in feasible) < max(s["flow_kg_s"] for s in feasible)
    assert all(s["gain_vs_baseline"] < 0 for s in feasible)
    assert u["fouling"]["scale"] == 2.0 and "feasible" in u["fouling"]
    assert u["not_quantified"]


def test_the_study_is_labelled_mvp_and_not_validated(study):
    assert study.label == "MVP" and study.validated is False
    assert ind.LABEL == "MVP"
    assert study.limitations and any("not validated" in x for x in study.limitations)
    prose = " ".join(ind.process.__doc__.split())
    assert "MVP" in prose and "validated against plant data" in prose


def test_to_dict_is_json_ready(study):
    d = study.to_dict()
    text = json.dumps(d)
    assert len(text) > 500
    assert d["label"] == "MVP" and d["validated"] is False and d["status"] == "ok"
    assert d["trust"]["decision"] == study.trust.decisao
    assert d["envelope"] and all({"name", "unit", "source"} <= set(q) for q in d["envelope"])


# --------------------------------------------------------------------------------------------- the rejection
def test_a_deliberately_infeasible_spec_is_rejected_with_the_reason():
    """A 34 degC return is colder than the envelope can deliver: the study must say so, with the measurement."""
    spec = ind.with_target(ind.ProcessSpec(), 34.0)
    r = ind.optimize_process(spec)
    assert r.status == "rejected" and r.optimum is None and r.gain is None
    assert r.trust.decisao == "REJECT"
    assert r.pareto == []
    joined = " ".join(r.reasons)
    assert "no operating point" in joined and "return temperature" in joined and "short by" in joined
    # the physics behind the reason: even at the envelope's maximum flow the return misses the spec
    coldest = ind.operating_point(spec, spec.envelope.flow_kg_s[1])
    assert coldest["t_hot_out_c"] > 34.0
    assert f"{coldest['t_hot_out_c']:.2f} degC" in joined


# --------------------------------------------------------------------------------------------- determinism
def test_the_same_seed_gives_the_same_optimum():
    spec = ind.ProcessSpec(scan_step_kg_s=0.5, budget=40, seed=0)
    a, b = ind.optimize_process(spec), ind.optimize_process(spec)
    assert a.status == b.status == "ok"
    assert a.optimum["flow_kg_s"] == b.optimum["flow_kg_s"]      # exact, not approximately
    assert a.optimum["pump_power_w"] == b.optimum["pump_power_w"]
    assert a.gain["relative"] == b.gain["relative"]
    assert a.benchmark == b.benchmark


# --------------------------------------------------------------------------------------------- the envelope
def test_the_envelope_outside_the_preset_domain_is_refused():
    with pytest.raises(ValueError, match="domain"):
        ind.ProcessSpec(envelope=ind.Envelope(flow_kg_s=(0.5, 50.0)))
    with pytest.raises(ValueError, match="domain"):
        ind.ProcessSpec(envelope=ind.Envelope(t_cold_in_c=100.0))
    with pytest.raises(ValueError, match="envelope"):
        ind.ProcessSpec(baseline_flow_kg_s=5.0)
    with pytest.raises(ValueError, match="domain"):
        ind.ProcessSpec(t_hot_target_c=120.0)
    # the envelope documents itself: every field with its unit and its source
    qs = ind.Envelope().quantities()
    assert {q.name for q in qs} == {"flow", "v_tube", "dp_tube_max", "F_min", "t_cold_in"}
    assert all(q.unit and q.source for q in qs)


def test_the_scenario_helpers_change_one_thing_at_a_time():
    spec = ind.ProcessSpec()
    warmer = ind.with_supply(spec, 31.0)
    assert warmer.envelope.t_cold_in_c == 31.0 and warmer.t_hot_target_c == spec.t_hot_target_c
    assert spec.envelope.t_cold_in_c == 29.0, "the spec is frozen: a helper returns a new one"
    point = ind.operating_point(spec, 45.0)
    assert point["feasible"]
    assert point["q_w"] > 0 and point["U_w_m2k"] > 0
    assert [c["constraint"] for c in point["constraints"]] == [c.name for c in ind.constraints(spec)]
