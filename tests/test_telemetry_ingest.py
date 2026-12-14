"""Sensor ingestion: every value says where it came from, and no protocol is claimed to work."""
from __future__ import annotations

import importlib.util
import json
import queue
import time

import numpy as np
import pytest

from pinneapple_systems.digital_twin.ingest import (
    FILLED,
    GAP,
    OBSERVED,
    Grid,
    Reading,
    align,
    capabilities,
    correct_drift,
    detect_drift,
    ingest,
    summarise,
)


def test_a_reading_on_its_own_instant_is_observed():
    grid = Grid(0.0, 1.0, 3)
    a = align([(0.0, 10.0), (1.0, 11.0), (2.0, 12.0)], grid)
    assert list(a.source) == [OBSERVED] * 3
    assert np.allclose(a.values, [10.0, 11.0, 12.0])
    assert a.coverage() == 1.0
    assert a.report["n_filled"] == 0


def test_a_reading_without_a_number_is_not_a_measurement():
    """``Reading(1.0, None)`` is a datapoint that arrived empty, not a zero."""
    grid = Grid(0.0, 1.0, 3)
    a = align([Reading(0.0, 10.0), Reading(1.0, None), Reading(2.0, 12.0)], grid, max_gap_s=0.5)
    assert list(a.source) == [OBSERVED, GAP, OBSERVED]
    assert np.isnan(a.values[1])
    assert a.report["n_missing_value"] == 1


def test_a_held_value_is_labelled_filled_and_a_long_hole_is_a_gap():
    grid = Grid(0.0, 1.0, 5)
    readings = [(0.0, 20.0), (2.2, 25.0)]
    short = align(readings, grid, max_gap_s=1.5)
    long = align(readings, grid, max_gap_s=0.5)
    # "previous" holds forward only, so the instant before the second reading is a gap even
    # though a very close reading exists just after it
    assert list(short.source) == [OBSERVED, FILLED, GAP, FILLED, GAP]
    assert np.allclose(short.values[[0, 1]], [20.0, 20.0])
    assert list(long.source) == [OBSERVED] + [GAP] * 4
    assert long.report["longest_gap_steps"] == 4


def test_linear_interpolation_fills_between_measurements_and_never_extrapolates():
    grid = Grid(0.0, 1.0, 5)
    a = align([(1.0, 10.0), (3.0, 30.0)], grid, method="linear")
    assert list(a.source) == [GAP, OBSERVED, FILLED, OBSERVED, GAP]
    assert a.values[2] == pytest.approx(20.0)
    assert np.isnan(a.values[0]) and np.isnan(a.values[4])


def test_nearest_picks_the_side_that_is_closer():
    grid = Grid(0.0, 1.0, 3)
    a = align([(0.4, 1.0), (1.6, 2.0)], grid, method="nearest")
    assert a.values[0] == pytest.approx(1.0)  # 0.4 is nearer to 0 than 1.6 is
    assert a.values[2] == pytest.approx(2.0)
    assert a.values[1] == pytest.approx(1.0)


def test_a_repeated_timestamp_keeps_the_later_reading_and_says_so():
    grid = Grid(0.0, 0.5, 3)
    a = align([(0.0, 1.0), (0.5, 2.0), (0.5, 2.5)], grid, method="previous")
    assert a.report["n_repeated"] == 1
    assert a.values[1] == pytest.approx(2.5)


def test_out_of_order_readings_are_counted_and_sorted():
    grid = Grid(0.0, 1.0, 3)
    a = align([(2.0, 12.0), (0.0, 10.0), (1.0, 11.0)], grid)
    assert a.report["n_out_of_order"] == 1  # one reading arrived before its predecessor
    assert np.allclose(a.values, [10.0, 11.0, 12.0])


def test_a_reading_outside_the_grid_is_counted_not_silently_dropped():
    grid = Grid(0.0, 1.0, 3)
    a = align([(-5.0, 1.0), (0.0, 10.0), (1.0, 11.0), (2.0, 12.0), (9.0, 13.0)], grid)
    assert a.report["n_out_of_span"] == 2
    assert a.report["n_readings"] == 5


def test_an_empty_stream_is_an_error_not_an_aligned_signal_of_gaps():
    with pytest.raises(ValueError, match="no readings"):
        align([], Grid(0.0, 1.0, 3))


def test_a_stream_of_only_empty_readings_is_an_error_as_well():
    with pytest.raises(ValueError, match="no reading carried a finite value"):
        align([Reading(0.0, None), Reading(1.0, None)], Grid(0.0, 1.0, 2))


def test_the_grid_refuses_a_zero_step():
    with pytest.raises(ValueError, match="step must be positive"):
        Grid(0.0, 0.0, 3)
    with pytest.raises(ValueError, match="n_steps must be at least 1"):
        Grid(0.0, 1.0, 0)


def test_an_unknown_fill_method_is_named():
    with pytest.raises(ValueError, match="method must be one of"):
        align([(0.0, 1.0)], Grid(0.0, 1.0, 1), method="spline")


# ---------------------------------------------------------------------------
# drift
# ---------------------------------------------------------------------------

def _sensor_and_reference(n: int = 8, offset: float = 0.5, rate: float = 0.1):
    grid = Grid(0.0, 1.0, n)
    truth = np.linspace(20.0, 24.0, n)
    measured = align([(t, truth[i] + offset + rate * t) for i, t in enumerate(grid.times)], grid)
    reference = align([(t, truth[i]) for i, t in enumerate(grid.times)], grid)
    return grid, measured, reference, truth


def test_an_affine_drift_is_recovered_and_removed_exactly():
    _, measured, reference, truth = _sensor_and_reference()
    drift = detect_drift(measured, reference)
    assert drift.kind == "affine"
    assert drift.rate == pytest.approx(0.1, abs=1e-9)
    assert drift.n == 8
    assert drift.residual_rmse < 1e-12
    corrected = correct_drift(measured, drift)
    assert np.allclose(corrected.values, truth, atol=1e-9)
    assert "drift" in corrected.report
    assert "drift removed" in summarise(corrected)


def test_an_offset_model_is_available_when_the_bias_does_not_move():
    _, measured, reference, _ = _sensor_and_reference(rate=0.0, offset=0.25)
    drift = detect_drift(measured, reference, kind="offset")
    assert drift.rate == 0.0
    assert drift.offset == pytest.approx(0.25)


def test_drift_is_never_fitted_through_a_filled_value():
    """The rule that keeps interpolation error out of a calibration."""
    grid, measured, reference, _ = _sensor_and_reference(n=4)
    holes = align([(t, v) for t, v in zip(grid.times[::2], measured.values[::2], strict=True)],
                  grid, method="previous", max_gap_s=2.0)
    assert holes.report["n_filled"] == 2  # the grid instants with no reading were filled
    with pytest.raises(ValueError, match="measured on both sides"):
        detect_drift(align([(0.0, 1.0)], grid, method="previous"), reference)
    # with enough measured samples the filled ones are still excluded from the fit
    drift = detect_drift(holes, reference)
    assert drift.n == 2


def test_drift_between_two_different_grids_is_refused():
    _, measured, _, _ = _sensor_and_reference(n=4)
    other = align([(0.0, 1.0), (1.0, 2.0)], Grid(0.0, 1.0, 2))
    with pytest.raises(ValueError, match="different grids"):
        detect_drift(measured, other)


def test_a_wrong_drift_model_is_refused_rather_than_applied():
    grid = Grid(0.0, 1.0, 6)
    # a step in the middle is not drift, and no offset+rate model explains it
    measured = align([(t, 10.0 + (3.0 if i >= 3 else 0.0) + 0.01 * t) for i, t in enumerate(grid.times)], grid)
    reference = align([(t, 10.0) for t in grid.times], grid)
    with pytest.raises(ValueError, match="not drift, it is a different disagreement"):
        detect_drift(measured, reference, max_residual=0.1)


def test_an_unknown_drift_model_is_named():
    _, measured, reference, _ = _sensor_and_reference()
    with pytest.raises(ValueError, match="kind must be one of"):
        detect_drift(measured, reference, kind="quadratic")


def test_the_correction_does_not_turn_a_guess_into_a_measurement():
    grid, measured, reference, _ = _sensor_and_reference(n=4)
    sparse = align([(grid.times[0], measured.values[0]), (grid.times[3], measured.values[3])],
                   grid, method="linear")
    drift = detect_drift(measured, reference)
    corrected = correct_drift(sparse, drift)
    assert list(corrected.source) == list(sparse.source)
    assert corrected.report["n_filled"] == sparse.report["n_filled"]


def test_ingest_fits_the_drift_from_a_reference_in_one_call():
    grid, measured, reference, truth = _sensor_and_reference()
    readings = [(t, v) for t, v in zip(grid.times, measured.values, strict=True)]
    out = ingest(readings, grid, reference=reference)
    assert np.allclose(out.values, truth, atol=1e-9)
    assert out.report["drift"]["kind"] == "affine"
    assert out.report["n_observed"] == len(grid)


def test_ingest_refuses_a_drift_and_a_reference_at_once():
    grid, measured, reference, _ = _sensor_and_reference(n=4)
    drift = detect_drift(measured, reference)
    readings = list(zip(grid.times, measured.values, strict=True))
    with pytest.raises(ValueError, match="not both"):
        ingest(readings, grid, reference=reference, drift=drift)


def test_a_fitted_drift_can_be_applied_without_the_reference():
    grid, measured, reference, truth = _sensor_and_reference()
    drift = detect_drift(measured, reference)
    readings = list(zip(grid.times, measured.values, strict=True))
    out = ingest(readings, grid, drift=drift)
    assert np.allclose(out.values, truth, atol=1e-9)


def test_the_aligned_signal_serialises_its_provenance():
    grid = Grid(0.0, 1.0, 3)
    payload = align([(0.0, 1.0), (2.0, None)], grid, max_gap_s=1.0).to_dict()
    assert payload["source"] == [OBSERVED, FILLED, GAP]
    assert payload["values"][2] is None  # NaN is written as null, not as a number
    assert payload["coverage"] == pytest.approx(1 / 3)
    assert json.dumps(payload)  # every field is serialisable


# ---------------------------------------------------------------------------
# protocols: probed, never claimed
# ---------------------------------------------------------------------------

def test_every_protocol_reports_a_state_from_the_closed_vocabulary():
    caps = capabilities()
    assert set(caps) >= {"mqtt", "opcua", "modbus", "kafka"}
    for name, cap in caps.items():
        assert cap.protocol == name
        assert cap.state in ("ready", "dependency_missing", "not_implemented")
        assert cap.available == (cap.state == "ready")
        assert cap.note  # a state without a reason is not a diagnosis
        assert cap.to_dict()["available"] == cap.available


def test_the_probe_agrees_with_whether_the_library_is_actually_importable():
    caps = capabilities()
    for cap in caps.values():
        if cap.requires is None:
            assert cap.state == "ready", cap.note
        else:
            installed = importlib.util.find_spec(cap.requires) is not None
            assert cap.available == installed, cap.note


def test_opcua_is_not_reported_ready_when_its_client_library_is_absent():
    cap = capabilities()["opcua"]
    if importlib.util.find_spec("asyncua") is None:
        assert cap.state == "dependency_missing"
        assert "asyncua" in cap.note
        assert cap.stream_class == "OPCUAStream"  # it exists: missing library is not absence


_HAS_PAHO = importlib.util.find_spec("paho.mqtt.client") is not None


@pytest.mark.skipif(not _HAS_PAHO, reason="paho-mqtt not installed: MQTT ingestion is BLOCKED, not passing")
def test_mqtt_ingestion_delivers_an_observation_end_to_end():
    """A real broker, a real client, a real payload -- the protocol path, exercised."""
    from pinneapple_systems.digital_twin.io.mqtt_broker import MQTTBroker
    from pinneapple_systems.digital_twin.io.stream import MQTTStream

    broker = MQTTBroker(port=0).start()
    stream = MQTTStream(broker="127.0.0.1", topic="plant/line1/tc1", sensor_id="TC1",
                        field_names=["temperature"], port=broker.port)
    q: queue.Queue = queue.Queue()
    try:
        stream.start(q)
        time.sleep(0.5)
        broker.publish("plant/line1/tc1",
                       json.dumps({"timestamp": time.time(), "temperature": 412.5}).encode())
        obs = q.get(timeout=10.0)
    finally:
        stream.stop()
        broker.stop()
    assert obs.sensor_id == "TC1"
    assert obs.values["temperature"] == pytest.approx(412.5)
    # and what arrived is what the grid alignment consumes
    grid = Grid(float(obs.timestamp), 1.0, 1)
    aligned = align([(obs.timestamp, obs.values["temperature"])], grid)
    assert aligned.source[0] == OBSERVED
