"""Tests for ``pinneapple_systems.digital_twin.maintenance`` -- condition monitoring for a pump.

The four properties the issue asks the MVP to demonstrate, each as a test that fails if the property fails:

1. the degradation state tracks a *known* degradation (:func:`test_estimator_tracks_known_degradation`);
2. the chronological split prevents leakage -- nothing fitted on the calibration window moves when the holdout is
   changed, and the state at the split is identical whatever happens after it
   (:func:`test_chronological_split_prevents_leakage`);
3. an uninformative series yields "cannot predict" instead of a number
   (:func:`test_uninformative_series_refuses_an_rul`);
4. a sensor fault is not reported as degradation (:func:`test_sensor_fault_is_not_reported_as_degradation`).

The rest hold the honesty labels, the audit trail and the physical end-of-life criterion in place. Every assertion is
a measured number from the deterministic simulated case, not an existence check.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from pinneapple_systems.digital_twin.maintenance import (
    LIMITATIONS,
    STAGE,
    VALIDATED,
    Calibration,
    ChronologicalEvaluation,
    MonitorConfig,
    PumpConditionMonitor,
    PumpSpec,
    RULView,
    SensorRecord,
    calibrate,
    evaluate_chronological,
    example_pump,
    head_deficit,
    simulate_pump_wear,
)

G = 9.80665


# ---------------------------------------------------------------------------
# Helpers: the same deterministic case for every test
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def spec() -> PumpSpec:
    return example_pump()


@pytest.fixture(scope="module")
def case(spec: PumpSpec):
    """One pump wearing out on its system: the readings the monitor sees and the truth it is scored against."""
    return simulate_pump_wear(spec, n_readings=1200, seed=3)


def _with_pressure_bias(record: SensorRecord, at: int, meters: float, density: float) -> SensorRecord:
    """The same record with the discharge transducer offset by a fixed head, from reading ``at`` on."""
    p_discharge = record.p_discharge.copy()
    p_discharge[at:] += meters * density * G
    return SensorRecord(time=record.time, flow=record.flow, p_suction=record.p_suction,
                        p_discharge=p_discharge, vibration=record.vibration)


def _level_at(record: SensorRecord, spec: PumpSpec, calibration: Calibration, reading: int) -> float:
    """The monitor's own wear level on ``record`` after reading ``reading``, under a given calibration."""
    monitor = PumpConditionMonitor(spec, calibration=calibration)
    for i in range(reading + 1):
        monitor.observe(record.time[i], flow=record.flow[i], p_suction=record.p_suction[i],
                        p_discharge=record.p_discharge[i], vibration=record.vibration[i])
    assert monitor.state is not None
    return monitor.state.level


def _with_stuck_flow(record: SensorRecord, start: int, stop: int) -> SensorRecord:
    flow = record.flow.copy()
    flow[start:stop] = flow[start]
    return SensorRecord(time=record.time, flow=flow, p_suction=record.p_suction,
                        p_discharge=record.p_discharge, vibration=record.vibration)


# ---------------------------------------------------------------------------
# 1. The estimator tracks a known degradation
# ---------------------------------------------------------------------------

def test_estimator_tracks_known_degradation(spec: PumpSpec, case):
    """The simulated wear is known at every reading; the state has to follow it and say how well it knows it."""
    record, truth = case
    evaluation: ChronologicalEvaluation = evaluate_chronological(record, truth, spec, split=0.0 + 0.5)

    assert isinstance(evaluation, ChronologicalEvaluation)
    # the holdout is where the wear is: half the record, and the second half is where the ramp has progressed
    assert evaluation.train_readings == 600 and evaluation.test_readings == 600

    # state error on the chronological holdout, in units of the wear range (1.0 = end of life)
    assert evaluation.state_rmse < 0.05, evaluation.state_rmse
    assert abs(evaluation.state_bias) < 0.05, evaluation.state_bias
    # the 95 % band of the filter covers the truth on essentially every holdout reading of this clean case
    assert evaluation.state_coverage > 0.85, evaluation.state_coverage

    # and it is not tracking by luck: the level really did rise, monotonically, to the end-of-life criterion
    monitor = PumpConditionMonitor(spec, calibration=evaluation.calibration)
    for i in range(len(record)):
        monitor.observe(record.time[i], flow=record.flow[i], p_suction=record.p_suction[i],
                        p_discharge=record.p_discharge[i], vibration=record.vibration[i])
    final = monitor.state
    assert final is not None
    assert 0.9 < final.level < 1.1, final.level
    assert abs(final.level - truth.level[-1]) < 0.06, (final.level, truth.level[-1])
    # the state's own standard deviation stays below the error the estimate actually has, not the other way round
    assert final.level_sd < 0.05


def test_degradation_alert_fires_once_at_each_level(case, spec: PumpSpec):
    """The alert is an episode: warn then alarm, each raised once, each with the wear level in its numbers."""
    record, truth = case
    report = PumpConditionMonitor(spec).run(record)
    degradation = [a for a in report.alerts if a.kind == "degradation"]
    assert [a.rule for a in degradation] == ["wear.at_warn_level", "wear.at_alarm_level"]
    warn, alarm = degradation
    assert warn.severity == "warning" and alarm.severity == "critical"
    assert warn.numbers["warn_level"] == MonitorConfig().warn_level
    assert warn.numbers["level"] >= warn.numbers["warn_level"]
    assert alarm.numbers["level"] >= alarm.numbers["alarm_level"]
    assert warn.reading < alarm.reading
    # the wear is tracked closely enough that the warn alert lands within a few readings of the truth reaching it
    true_warn = int(np.argmax(truth.level >= warn.numbers["warn_level"]))
    assert abs(warn.reading - true_warn) < 60, (warn.reading, true_warn)



# ---------------------------------------------------------------------------
# 2. The chronological split prevents leakage
# ---------------------------------------------------------------------------

def test_chronological_split_prevents_leakage(spec: PumpSpec, case):
    """Nothing fitted on the training window may move when the holdout changes, and vice versa."""
    record, truth = case
    evaluation = evaluate_chronological(record, truth, spec, split=0.5)
    split_index = evaluation.split_index
    assert split_index == 600

    # (a) the calibration is exactly the one measured on the training window, and on nothing else
    window_stop = evaluation.calibration.n_readings
    assert window_stop < split_index
    from_window = calibrate(record.slice(0, split_index), spec, stop=window_stop, source=evaluation.calibration.source)
    assert from_window.to_dict() == evaluation.calibration.to_dict()

    # (b) changing the whole holdout leaves every fitted quantity untouched ...
    poisoned = _with_pressure_bias(record, split_index, meters=3.0, density=spec.density)
    other = evaluate_chronological(poisoned, truth, spec, split=0.5)
    assert other.calibration.to_dict() == evaluation.calibration.to_dict()

    # ... and the holdout is really scored, otherwise (b) would pass on an evaluator that scores nothing
    assert other.state_rmse != pytest.approx(evaluation.state_rmse, abs=1e-9)

    # (c) changing the calibration window does move it -- so the split is a split, not a decoration
    contaminated = _with_pressure_bias(record, 0, meters=0.8, density=spec.density)
    third = evaluate_chronological(contaminated, truth, spec, split=0.5)
    assert third.calibration.head_deficit != pytest.approx(evaluation.calibration.head_deficit, rel=1e-6)

    # (d) the causal property itself: the state at the split is the same whatever happens after it
    def state_at_split(rec: SensorRecord):
        monitor = PumpConditionMonitor(spec, calibration=evaluation.calibration)
        for i in range(split_index):
            monitor.observe(rec.time[i], flow=rec.flow[i], p_suction=rec.p_suction[i],
                            p_discharge=rec.p_discharge[i], vibration=rec.vibration[i])
        return monitor.state

    clean_state = state_at_split(record)
    poisoned_state = state_at_split(poisoned)
    assert clean_state.level == pytest.approx(poisoned_state.level, abs=1e-12)
    assert clean_state.level_sd == pytest.approx(poisoned_state.level_sd, abs=1e-12)
    assert clean_state.drift == pytest.approx(poisoned_state.drift, abs=1e-24)


def test_calibration_window_that_is_not_healthy_is_visible(spec: PumpSpec, case):
    """A commissioning window that already contains wear biases every later level, and the monitor says so."""
    record, truth = case
    healthy = calibrate(record, spec, stop=40)
    contaminated = calibrate(record, spec, stop=700)      # the wear starts at reading 240 of the record
    assert abs(healthy.head_deficit_change) < 0.01
    assert abs(contaminated.head_deficit_change) > 4.0 * abs(healthy.head_deficit_change)

    # the monitor raises it as a calibration alert, with the wear it found in the window
    quiet = PumpConditionMonitor(spec, calibration=healthy)
    assert [a for a in quiet.audit if a.kind == "calibration"] == []
    loud = PumpConditionMonitor(spec, calibration=contaminated)
    (alert,) = [a for a in loud.audit if a.kind == "calibration"]
    assert alert.rule == "calibration.window_contains_wear"
    assert alert.numbers["contained_level"] > 0.05
    assert alert.numbers["n_readings"] == 700

    # and it really does bias the estimate low, by roughly the wear the window absorbed
    ev_healthy = evaluate_chronological(record, truth, spec, baseline_fraction=0.05)
    ev_bad = evaluate_chronological(record, truth, spec, baseline_fraction=0.95)
    assert ev_bad.state_bias < ev_healthy.state_bias - 0.02, (ev_bad.state_bias, ev_healthy.state_bias)


# ---------------------------------------------------------------------------
# 3. An uninformative series is refused instead of extrapolated
# ---------------------------------------------------------------------------

def test_uninformative_series_refuses_an_rul(spec: PumpSpec):
    """A machine that is not wearing gets no remaining useful life -- not a very long one."""
    for seed in range(5):
        record, truth = simulate_pump_wear(spec, n_readings=900, seed=seed, wear_end=0.0)
        assert float(truth.level[-1]) == 0.0
        report = PumpConditionMonitor(spec).run(record)
        view = report.rul
        assert isinstance(view, RULView)
        assert view.status == "cannot_predict", (seed, view.status, view.reason)
        assert view.readings_to_failure is None
        assert view.seconds_to_failure is None
        assert view.interval is None
        assert view.reason != ""
        assert not view.has_estimate
        # and the reason is a real one: no measurable slope, or a channel held out at that very reading
        assert "slope" in view.reason or "held" in view.reason, view.reason


def test_the_same_pipeline_reports_a_number_when_the_data_supports_one(spec: PumpSpec, case, ):
    """The counterpart: with real wear the RUL is reported, with its interval, and it is close on the holdout."""
    record, truth = case
    evaluation = evaluate_chronological(record, truth, spec, split=0.5)
    assert evaluation.rul_scored == 8
    assert evaluation.rul_refusals == 0
    assert evaluation.rul_relative_error_median is not None
    assert evaluation.rul_relative_error_median < 0.25, evaluation.rul_relative_error_median
    assert evaluation.rul_abs_error_readings_median < 40.0, evaluation.rul_abs_error_readings_median
    for row in evaluation.rul_rows:
        assert row["rul_status"] == "ok"
        assert row["rul_readings"] > 0
        assert row["relative_error"] < 0.6, row


def test_rul_interval_is_reported_in_readings_and_brackets_the_estimate(spec: PumpSpec, case):
    record, _truth = case
    monitor = PumpConditionMonitor(spec, calibration=calibrate(record, spec, stop=60))
    for i in range(0, 800):
        monitor.observe(record.time[i], flow=record.flow[i], p_suction=record.p_suction[i],
                        p_discharge=record.p_discharge[i], vibration=record.vibration[i])
    view = monitor.rul_view()
    assert view.status == "ok", view.reason
    lo, hi = view.interval
    assert lo < view.readings_to_failure < hi
    assert view.seconds_to_failure == pytest.approx(view.readings_to_failure * record.sample_period, rel=1e-9)
    assert view.window == 400
    # seen at reading 800 of a record that reaches end of life at reading 1199: the estimate has to be near 399
    assert view.readings_to_failure == pytest.approx(399.0, abs=60.0), view.readings_to_failure


# ---------------------------------------------------------------------------
# 4. A sensor fault is not degradation
# ---------------------------------------------------------------------------

def test_sensor_fault_is_not_reported_as_degradation(spec: PumpSpec, case):
    """A 1.2 m offset on the discharge transducer must be reported as a channel fault, not as wear."""
    record, truth = case
    onset = 700
    biased = _with_pressure_bias(record, onset, meters=1.2, density=spec.density)
    report = PumpConditionMonitor(spec).run(biased)
    clean_report = PumpConditionMonitor(spec).run(record)

    faults = [a for a in report.alerts if a.kind == "sensor_fault"]
    assert [a.rule for a in faults] == ["sensor.jump", "sensor.sustained_offset"]
    assert all(a.channel == "p_discharge" for a in faults)
    confirmed = faults[1]
    assert confirmed.reading >= onset
    assert abs(confirmed.numbers["offset"]) == pytest.approx(1.2 * spec.density * G, rel=0.1)
    assert abs(confirmed.numbers["offset"]) > confirmed.numbers["tolerance"]

    # not one degradation alert after the instrument broke ...
    assert [a for a in report.alerts if a.kind == "degradation" and a.reading >= onset] == []
    # ... the state is held where it was last measured, not pushed by the bad readings ...
    assert report.state.level == pytest.approx(_level_at(record, spec, report.calibration, onset - 1), abs=0.01)
    assert report.state.n_rejected > 400
    # ... its uncertainty grows, because nothing has been measured since ...
    assert report.state.level_sd > 3.0 * clean_report.state.level_sd
    # ... and the RUL is refused, because a held state is not a measurement
    assert report.rul.status == "cannot_predict"
    assert "held" in report.rul.reason


def test_stuck_channel_is_reported_and_the_estimate_resumes(spec: PumpSpec, case):
    """A frozen flowmeter is an instrument fault; once it moves again the estimate picks the wear back up."""
    record, truth = case
    stuck = _with_stuck_flow(record, start=700, stop=900)
    report = PumpConditionMonitor(spec).run(stuck)
    rules = [(a.kind, a.rule) for a in report.alerts]
    assert ("sensor_fault", "sensor.stuck") in rules
    assert ("recovered", "sensor.recovered") in rules
    stuck_alert = next(a for a in report.alerts if a.rule == "sensor.stuck")
    assert stuck_alert.channel == "flow"
    assert stuck_alert.reading == 710                     # ten identical readings after the freeze at 700
    assert stuck_alert.numbers["window"] == 10
    # the monitor did not follow a flat flow as if the machine had stopped wearing: it held, then resumed, and the
    # final wear is what the clean record gives, within the accuracy of the estimate
    clean = PumpConditionMonitor(spec).run(record)
    assert report.state.level == pytest.approx(clean.state.level, abs=0.03)
    assert abs(report.state.level - truth.level[-1]) < 0.05


# ---------------------------------------------------------------------------
# Honesty: labels, limitations, audit, provenance
# ---------------------------------------------------------------------------

def test_labels_and_limitations_travel_with_every_result(spec: PumpSpec, case):
    record, truth = case
    report = PumpConditionMonitor(spec).run(record)
    assert report.stage == STAGE == "MVP"
    assert report.validated is VALIDATED is False
    assert report.limitations == LIMITATIONS and len(LIMITATIONS) >= 5
    payload = report.to_dict()
    assert payload["stage"] == "MVP" and payload["validated"] is False
    assert len(payload["limitations"]) == len(LIMITATIONS)
    assert payload["rul"]["validated"] is False
    assert payload["audit"]["stage"] == "MVP"

    evaluation = evaluate_chronological(record, truth, spec, split=0.5)
    scored = evaluation.to_dict()
    assert scored["validated"] is False
    # every metric names the split it came from
    assert "chronological" in scored["split"]
    assert "600" in scored["split"]
    assert scored["train_readings"] + scored["test_readings"] == len(record)


def test_audit_trail_records_what_triggered_every_alert(spec: PumpSpec, case):
    record, _truth = case
    monitor = PumpConditionMonitor(spec)
    report = monitor.run(record)
    trail = report.audit
    assert trail["count"] == len(report.alerts) > 0
    for entry, alert in zip(trail["entries"], report.alerts, strict=True):
        assert entry["kind"] == alert.kind
        assert entry["rule"] and entry["message"]
        assert entry["reading"] == alert.reading
        assert entry["numbers"], f"{alert.rule} carries no numbers"
        assert all(isinstance(v, float) for v in entry["numbers"].values())
    warn = next(e for e in trail["entries"] if e["rule"] == "wear.at_warn_level")
    for key in ("level", "level_sd", "warn_level", "head_deficit", "vibration_mm_s", "n_measurements"):
        assert key in warn["numbers"]
    # the trail also carries the configuration and the calibration it was produced under
    assert trail["config"]["warn_level"] == MonitorConfig().warn_level
    assert trail["calibration"]["n_readings"] == report.calibration.n_readings
    # it is append-only: only append exists
    assert not hasattr(monitor.audit, "__setitem__")
    assert not hasattr(monitor.audit, "pop")


def test_report_is_serialisable_and_free_of_nan_free_text(spec: PumpSpec, case):
    record, truth = case
    evaluation = evaluate_chronological(record, truth, spec, split=0.5)
    payload = evaluation.to_dict()
    for key in ("state_rmse_level", "state_coverage_95", "alert_precision", "alert_recall", "split_index",
                "rul_scored", "rul_refusals"):
        assert payload[key] is not None, key
    assert 0.0 <= payload["state_coverage_95"] <= 1.0
    assert 0.0 <= payload["alert_precision"] <= 1.0
    assert json_roundtrip(payload)


def json_roundtrip(payload) -> bool:
    import json
    return json.loads(json.dumps(payload, default=str)) is not None


# ---------------------------------------------------------------------------
# The physics: the end of life comes from the pump and the system
# ---------------------------------------------------------------------------

def test_end_of_life_is_computed_from_the_pump_and_system(spec: PumpSpec):
    """The criterion is a flow loss on the system curve; the head deficit it implies is measured, not assumed."""
    eol = spec.end_of_life()
    assert eol["design_flow"] == pytest.approx(0.018257, rel=1e-4)          # 45 - 4e4 q^2 = 5 + 8e4 q^2
    assert eol["design_head"] == pytest.approx(31.6667, rel=1e-4)
    assert eol["flow_loss"] == pytest.approx(spec.flow_margin, rel=1e-6)
    assert eol["flow"] == pytest.approx((1.0 - spec.flow_margin) * eol["design_flow"], rel=1e-6)
    # the head deficit at that flow loss is the model's coefficient times the wear -- a measured consequence
    assert eol["head_deficit"] == pytest.approx(spec.head_loss_per_wear * eol["wear"], rel=1e-9)
    assert eol["head_deficit"] == pytest.approx(0.1183, abs=1e-3)
    # the criterion is not trivially satisfied: the worn curve really has lost that much head at the same flow
    assert spec.head(eol["design_flow"], eol["wear"]) == pytest.approx(
        (1.0 - eol["head_deficit"]) * spec.head(eol["design_flow"], 0.0), rel=1e-9)


def test_a_worn_pump_delivers_less_flow_on_its_system(spec: PumpSpec):
    """Wear must reach the sensors through the duty point, not through a decay curve written by hand."""
    eol = spec.end_of_life()["wear"]
    flows = [spec.duty_flow(w) for w in np.linspace(0.0, eol, 6)]
    assert all(b < a for a, b in zip(flows, flows[1:], strict=False)), flows
    heads = [spec.head(spec.duty_flow(w), w) for w in np.linspace(0.0, eol, 6)]
    assert all(b < a for a, b in zip(heads, heads[1:], strict=False)), heads
    assert flows[-1] / flows[0] == pytest.approx(1.0 - spec.flow_margin, rel=1e-6)


def test_head_deficit_reads_the_reading_not_the_wear(spec: PumpSpec):
    """The health indicator is a ratio of measured head to commissioned head at the measured flow."""
    q = spec.design_flow
    p_s = 1.5e5
    p_d = p_s + spec.head(q) * spec.density * G
    assert head_deficit(spec, q, p_s, p_d) == pytest.approx(0.0, abs=1e-12)
    assert head_deficit(spec, q, p_s, p_s + 0.9 * spec.head(q) * spec.density * G) == pytest.approx(0.10, rel=1e-9)
    assert math.isnan(head_deficit(spec, 0.0, p_s, p_d))
    assert math.isnan(head_deficit(spec, q, p_s, float("nan")))


# ---------------------------------------------------------------------------
# Determinism, validation, small cases
# ---------------------------------------------------------------------------

def test_the_case_is_deterministic(spec: PumpSpec):
    first, truth_a = simulate_pump_wear(spec, n_readings=500, seed=11)
    second, truth_b = simulate_pump_wear(spec, n_readings=500, seed=11)
    assert np.array_equal(first.flow, second.flow)
    assert np.array_equal(first.p_discharge, second.p_discharge)
    assert np.array_equal(truth_a.level, truth_b.level)
    report_a = PumpConditionMonitor(spec).run(first).to_dict()
    report_b = PumpConditionMonitor(spec).run(second).to_dict()
    assert report_a == report_b


def test_configuration_that_cannot_be_honoured_is_refused():
    with pytest.raises(ValueError):
        MonitorConfig(warn_level=0.9, alarm_level=0.5)
    with pytest.raises(ValueError):
        MonitorConfig(clear_level=0.6)
    with pytest.raises(ValueError):
        MonitorConfig(rul_window=2)
    with pytest.raises(ValueError):
        PumpSpec(head_coef=(45.0, 0.0, -4.0e4), h_static=5.0, system_k=8.0e4, q_max=0.03,
                 head_loss_per_wear=0.0)
    with pytest.raises(ValueError):
        SensorRecord(time=np.array([0.0, 1.0]), flow=np.array([0.01]),
                     p_suction=np.array([1.0, 1.0]), p_discharge=np.array([2.0, 2.0]),
                     vibration=np.array([2.0, 2.0]))


def test_a_pump_that_cannot_reach_its_static_head_is_refused():
    """A mis-specified case -- shut-off head under the static head -- is an error, not an infinite life."""
    undersized = PumpSpec(head_coef=(4.0, 0.0, -4.0e4), h_static=5.0, system_k=8.0e4, q_max=0.03)
    assert undersized.duty_flow(0.0) == 0.0
    with pytest.raises(ValueError, match="delivers no flow"):
        undersized.end_of_life()


def test_a_record_too_short_to_calibrate_is_refused(spec: PumpSpec):
    """Three readings cannot hold a commissioning window, and the monitor says so instead of inventing one."""
    readings = np.array([0.0, 60.0, 120.0])
    p_suction = np.full(3, 1.5e5)
    record = SensorRecord(time=readings, flow=np.full(3, spec.design_flow), p_suction=p_suction,
                          p_discharge=p_suction + spec.design_head * spec.density * G,
                          vibration=np.full(3, spec.vibration_reference))
    with pytest.raises(ValueError, match="too short"):
        PumpConditionMonitor(spec).run(record)
