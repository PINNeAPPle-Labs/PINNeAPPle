"""The acceleration MVP (#1838): measured cost, leakage-safe learning, calibration, gates and refusals.

Everything here asserts on numbers the run produced — the solver's own wall time, the surrogate's error against the
solver, the physical residual of the prediction, the verdict agreement and the refusals. A test that only checked
that a function returned is not a test of a claim about physics.
"""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_industrial import acceleration as acc


def _design(**over):
    base = {"heat_density": 6.0e7, "base_length": 0.06, "base_width": 0.05, "conductivity": 220.0}
    return {**base, **over}


# --------------------------------------------------------------------------- the case and the solver
def test_the_closed_form_and_the_finite_elements_answer_the_same_question():
    """The independent reference: the Fourier series of the same boundary-value problem, not a refinement of the FEM.

    Both are solved/measured, and the difference is the discretisation error of the solver — the number that bounds
    how good a surrogate trained on it can be.
    """
    case = acc.PlateCase(cells_per_axis=32, probes=9)
    out = acc.solve_design(_design(), case)
    ref = acc.exact_rise(_design(), out["field"]["x"], out["field"]["y"], case)
    rel = np.linalg.norm(out["field"][acc.FIELD].ravel() - ref.ravel()) / np.linalg.norm(ref.ravel())
    assert rel < 5e-3, rel
    # the peak of the two agrees much more tightly than the field's relative L2, because the peak is a node value
    assert abs(out["outputs"]["peak_rise"] - ref.max()) / ref.max() < 2e-3
    assert out["outputs"]["peak_rise"] > 0 and out["outputs"]["mean_rise"] > 0
    assert out["outputs"]["mean_rise"] < out["outputs"]["peak_rise"]     # a source term heats the interior most
    assert out["outputs"]["peak_temperature"] == pytest.approx(
        case.t_ambient_k + out["outputs"]["peak_rise"], rel=1e-12)


def test_the_field_of_the_solver_passes_the_library_trust_card():
    """The solver is checked before it is trusted: equation, boundary values, conservation, closed form."""
    case = acc.PlateCase(cells_per_axis=32, probes=11)
    out = acc.solve_design(_design(), case)
    assert out["checks"]["decision"] == "APPROVED", out["checks"]["reasons"]
    assert out["checks"]["residual"] < 5e-2
    assert out["checks"]["boundary"] < 2e-2          # the four edges are held exactly
    assert out["checks"]["reference"] < 5e-2


def test_the_grid_convergence_study_is_in_the_asymptotic_range():
    """Three refinements of the same design: the observed order must be near the scheme's and the GCI finite."""
    ref = acc.verify_reference(acc.PlateCase(cells_per_axis=32, probes=9), levels=(12, 16, 24))
    assert ref["gci"]["status"] in ("pass", "warn")
    assert 1.0 < ref["gci"]["p"] < 2.5, ref["gci"]
    assert ref["peak_error_rel"] < 5e-3
    # Richardson extrapolation agrees with the closed form to well under a percent
    assert abs(ref["gci"]["extrapolated"] - ref["series_peak_rise_k"]) / ref["series_peak_rise_k"] < 5e-3


def test_an_unknown_or_out_of_range_design_is_refused_before_the_solver_runs():
    case = acc.PlateCase(cells_per_axis=16, probes=7)
    assert case.validate(_design(conductivity=10.0))                 # below the material envelope
    assert case.validate(_design(base_length=0.5))
    assert case.validate({"heat_density": 1e7})                      # missing inputs, named one by one
    assert any("missing" in m for m in case.validate({"heat_density": 1e7}))
    assert case.validate(_design()) == []
    with pytest.raises(ValueError):
        acc.solve_design(_design(conductivity=10.0), case)


def test_the_simulator_records_a_failure_instead_of_swallowing_it():
    """A refused design comes back as ``ok=False`` with the reason, and the campaign can record that row."""
    sim = acc.ConductionPlateSimulator(acc.PlateCase(cells_per_axis=16, probes=7))
    bad = sim.run(_design(conductivity=5000.0), "")
    assert bad.ok is False and "conductivity" in bad.message
    good = sim.run(_design(), "")
    assert good.ok and set(good.outputs) == set(acc.SCALARS) | {"peak_temperature"}
    assert good.cost_s > 0 and good.fields[acc.FIELD].shape == (7 * 7,)


# --------------------------------------------------------------------------- the study
@pytest.fixture(scope="module")
def study():
    """One small but complete study: 20 designs on a coarse mesh, the same code path as the documented run."""
    return acc.run_study(n_doe=20, out="/tmp/pinneapple_acceleration_test", case=acc.PlateCase(cells_per_axis=20,
                                                                                                probes=9),
                         k_folds=4, n_repeats=5, field_families=("pod_gp",))


def test_the_study_measures_the_solver_it_calls(study):
    s = study.solver
    assert s["n_cases"] == 20
    assert s["total_s"]["median"] > 0 and s["wall_total_s"] > s["total_s"]["median"]
    assert s["solve_s"]["median"] > 0
    assert s["total_s"]["max"] >= s["total_s"]["median"] >= s["total_s"]["min"]


def test_the_split_is_leakage_safe(study):
    """The held-out region is a material family the campaign never trained on, and no id is in two splits."""
    ids = study.dataset["split"]
    assert ids["train"] > 0 and ids["extrapolation"] > 0
    import json
    spec = json.load(open(f"{study.folder}/dataset/plate.json"))
    train = set(spec["splits"]["train"])
    held = set(spec["x_pinneapple_study"]["extrapolation"])
    assert train and held and not (train & held)
    # every held-out design really is above the threshold that defines the region
    x = np.load(f"{study.folder}/dataset/plate.npz")["all__X"]
    names = [c["name"] for c in spec["columns"] if c["role"] == "input"]
    k = names.index("conductivity")
    rows = {str(i): x[j, k] for j, i in enumerate(np.load(f"{study.folder}/dataset/plate.npz")["ids"])}
    assert all(rows[i] > acc.CASE.holdout_conductivity_above for i in held)


def test_the_interval_is_calibrated_on_data_it_did_not_see(study):
    cal = study.calibration
    assert cal["nominal"] == pytest.approx(0.9)
    rows = [r for r in cal["per_model"].values() if r.get("test_n")]
    assert rows, "no model was scored"
    coverage = [r["test_coverage90_conformal"] for r in rows if r.get("test_coverage90_conformal") is not None]
    assert coverage and min(coverage) > 0.5, coverage      # it covers most of the held-out points
    # the calibrated interval is wider than the raw Gaussian one, or the raw one under-covers: the calibration is
    # doing something measurable
    raw = [r["test_coverage90_raw"] for r in rows if r.get("test_coverage90_raw") is not None]
    assert raw and min(coverage) >= min(raw) - 1e-12


def test_the_accuracy_is_the_measured_accuracy(study):
    c = study.comparison
    assert c["peak_rise"]["rel_mean_pct"] < 40.0, c["peak_rise"]
    assert 0.0 < c["peak_rise"]["rmse_k"] < 30.0
    # the solver's field against the closed form is the floor the surrogate inherits
    assert c["field"]["solver_vs_reference_pct"] < 5.0
    assert c["field"]["rel_l2_mean_pct"] > 0.0


def test_the_prediction_is_held_to_the_equation_and_not_only_to_the_error(study):
    """The gate is a measurement, not a decoration: the number is reported either way and a family that misses the
    tolerance is marked ineligible (and is therefore never the one the decision surface answers with)."""
    c = study.comparison
    gate = study.board["gate"]
    assert c["residual"]["solver"] is not None and c["residual"]["surrogate"] is not None
    assert gate["factor"] == acc.FIELD_RESIDUAL_FACTOR
    assert gate["residual_tolerance"] == pytest.approx(acc.FIELD_RESIDUAL_FACTOR * gate["solver_residual"])
    assert c["boundary"]["surrogate"] < 2e-2                 # a POD field keeps the edges it learned
    if study.board["selection"]["choice"][acc.FIELD] is not None:
        assert c["residual"]["surrogate"] <= gate["residual_tolerance"]
    else:
        assert c["field"]["gate_passed"] is False            # ineligible, and said so
        assert study.board["selection"]["reasons"][acc.FIELD] == "no family passes every physics check"


def test_no_speedup_is_claimed_without_the_two_measurements(study):
    c = study.comparison
    assert c["latency_ms"]["n"] > 0 and c["latency_ms"]["median"] > 0
    assert c["solver_median_s"] > 0
    assert c["speedup_x"] == pytest.approx(c["solver_median_s"] / (c["latency_ms"]["median"] / 1e3), rel=1e-6)
    assert c["throughput_per_s"]["surrogate"] > c["throughput_per_s"]["solver"]
    assert c["break_even"] > 0 and c["training_s"] > 0


def test_the_verdicts_agree_with_the_solver_and_disagreements_are_counted(study):
    d = study.decisions
    assert d["total"] == study.dataset["split"]["test"] + study.dataset["split"]["extrapolation"]
    assert d["agree"] + d["wrong"] + d["undecided"] == d["n"]
    assert d["n"] + d["out_of_domain"] == d["total"]
    assert d["agree"] >= d["wrong"]
    for row in d["rows"]:
        assert row["solver_verdict"] in ("PASS", "FAIL")
        assert row["verdict"] in ("PASS", "FAIL", "UNDECIDED")


def test_out_of_domain_queries_are_refused_with_their_reason(study):
    r = study.refusals
    assert r["n"] >= 3 and r["rejected"] == r["n"], r          # every query outside the evidence is refused
    statuses = {row["what"]: row["status"] for row in r["rows"]}
    inside = [s for w, s in statuses.items() if w.startswith("inside")]
    assert inside == ["supported"]                              # a trained design is answered
    outside = {w: s for w, s in statuses.items() if not w.startswith("inside")}
    assert set(outside.values()) <= {"out_of_domain", "refused"}
    held = statuses["the held-out material region (never trained on)"]
    assert held == "out_of_domain"


def test_the_surface_refuses_a_design_outside_the_case_before_asking_the_gate(study):
    surface = study.surface
    ans = surface.decide(_design(conductivity=900.0))
    assert ans["status"] == "refused" and ans["verdict"] == "UNDECIDED" and ans["peak_temperature"] is None
    assert "conductivity" in ans["reason"]


def test_a_supported_decision_carries_a_value_and_an_interval(study):
    """A query the gate supports answers with the value, the calibrated band and a verdict against the limit."""
    surface = study.surface
    inside = next(r for r in study.refusals["rows"] if r["what"].startswith("inside the trained region"))
    ans = surface.decide(inside["params"])
    assert ans["status"] == "supported"
    lo, hi = ans["interval90"]
    assert lo <= ans["peak_temperature"] <= hi
    assert ans["verdict"] in ("PASS", "FAIL", "UNDECIDED")
    assert "limit" in ans["reason"]
    assert ans["latency_s"] > 0


def test_the_study_writes_json_and_markdown_with_its_labels(study):
    import json
    data = json.load(open(f"{study.folder}/study.json"))
    assert data["label"] == "MVP" and data["validated"] is False
    assert len(data["limitations"]) >= 5
    assert data["contract"]["inputs"] and data["contract"]["assumptions"]
    assert data["comparison"]["method"]["latency"]
    assert data["refusals"]["rule"]
    md = open(f"{study.folder}/study.md").read()
    assert "Validated against plant data or a measurement: `False`" in md
    assert "## Limitations" in md


def test_the_same_inputs_give_the_same_dataset(study):
    """Determinism: the DOE is seeded and the FEM has no randomness, so the dataset digest is a function of it."""
    again = acc.run_study(n_doe=20, out="/tmp/pinneapple_acceleration_test_2",
                          case=acc.PlateCase(cells_per_axis=20, probes=9), k_folds=4, n_repeats=3,
                          field_families=("pod_gp",))
    assert again.dataset["digest"] == study.dataset["digest"]
    assert again.dataset["split"] == study.dataset["split"]
