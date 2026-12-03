"""Construction of a twin from an operating record (#948): the structure, the calibration, the out-of-sample
validation, the validity envelope, and the package that answers scenarios without the dataset.

Every number asserted here is derived from the plant that generated the record, never from what the builder returned:
a steady-state gain of a known slope, a multivariable linear plant whose least-squares answer is the plant's own
coefficients, a power law, an exponential user structure, and a holdout the test corrupts by a known factor so the
metrics have a closed form. The interface with ``DigitalTwin`` is exercised on a real update loop, and the package is
read back in a second interpreter whose working directory holds ``twin.json`` and nothing else.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

from pinneapple_systems.digital_twin import DigitalTwin, DigitalTwinConfig
from pinneapple_systems.digital_twin.builder import (
    MIN_R2_TO_PUBLISH,
    STRUCTURES,
    Structure,
    TwinPackage,
    build_twin,
    load_twin,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

GAIN_LEVEL = 40.0      # bar, the target at the reference operating point
GAIN = 2.5             # bar per m3/h
GAIN_U0 = 12.0         # m3/h, the reference operating point


def _gain_record(n: int = 200, u_lo: float = 10.0, u_hi: float = 20.0) -> dict[str, np.ndarray]:
    """A plant that is exactly a steady-state gain: y = 40 + 2.5 (u - 12), u in m3/h, y in bar."""
    u = np.linspace(u_lo, u_hi, n)
    return {"u": u, "y": GAIN_LEVEL + GAIN * (u - GAIN_U0)}


def _fit_exponential(columns, y):
    """A user structure: y = scale exp(rate u), calibrated by least squares on the logarithms."""
    (_, u), = columns.items()
    slope, intercept = np.polyfit(u, np.log(y), 1)
    return {"scale": float(np.exp(intercept)), "rate": float(slope)}


def _predict_exponential(columns, params):
    (_, u), = columns.items()
    return params["scale"] * np.exp(params["rate"] * u)


EXPONENTIAL = Structure(name="exponential_growth", predict=_predict_exponential, fit=_fit_exponential, n_inputs=1)


def test_the_stationary_gain_is_the_slope_of_the_plant():
    twin = build_twin(_gain_record(), "stationary_gain", target="y", inputs=["u"])
    assert twin.params["gain"] == pytest.approx(GAIN, rel=1e-12)
    u = np.array([10.0, 12.0, 20.0])                       # the plant at three operating points
    assert twin.predict({"u": u}).values == pytest.approx(GAIN_LEVEL + GAIN * (u - GAIN_U0), rel=1e-12)
    assert twin.validation.rmse == pytest.approx(0.0, abs=1e-9)
    assert twin.validation.r2 == pytest.approx(1.0, abs=1e-12)
    assert twin.usable and twin.structure_name == "stationary_gain"


def test_the_linear_structure_recovers_the_multivariable_coefficients():
    rng = np.random.default_rng(7)
    n = 400
    u1, u2 = rng.uniform(0.0, 10.0, n), rng.uniform(-5.0, 5.0, n)
    flow = 1.5 + 2.0 * u1 - 0.75 * u2                       # the plant, exactly linear and noiseless
    twin = build_twin({"u1": u1, "u2": u2, "flow": flow}, "linear", target="flow", inputs=["u1", "u2"])
    assert twin.params["intercept"] == pytest.approx(1.5, rel=1e-10)
    assert twin.params["u1"] == pytest.approx(2.0, rel=1e-10)
    assert twin.params["u2"] == pytest.approx(-0.75, rel=1e-10)
    assert twin.validation.rmse == pytest.approx(0.0, abs=1e-9)
    assert twin.validation.r2 == pytest.approx(1.0, abs=1e-12)


def test_the_linear_fit_is_the_closed_form_least_squares_solution():
    rng = np.random.default_rng(13)
    n = 250
    u1, u2 = rng.uniform(-2.0, 3.0, n), rng.uniform(0.0, 4.0, n)
    design = np.column_stack([np.ones(n), u1, u2])
    y = design @ np.array([0.4, -1.25, 3.5]) + 0.05 * rng.standard_normal(n)
    params = STRUCTURES["linear"].fit({"u1": u1, "u2": u2}, y)
    # the normal equations, solved directly, are the same least-squares answer the structure fits by SVD
    closed_form = np.linalg.solve(design.T @ design, design.T @ y)
    assert [params["intercept"], params["u1"], params["u2"]] == pytest.approx(list(closed_form), rel=1e-9)


def test_the_power_law_recovers_scale_and_exponent():
    u = np.linspace(1.5, 6.0, 150)
    pressure = 3.0 * u**2.0                                 # a known scale (bar) and exponent (-)
    twin = build_twin({"u": u, "pressure": pressure}, "power_law", target="pressure", inputs=["u"])
    assert twin.params["scale"] == pytest.approx(3.0, rel=1e-9)
    assert twin.params["u"] == pytest.approx(2.0, rel=1e-9)
    assert twin.predict({"u": np.array([2.0, 4.0])}).values == pytest.approx(3.0 * np.array([4.0, 16.0]), rel=1e-9)
    assert twin.validation.r2 == pytest.approx(1.0, abs=1e-12)
    with pytest.raises(ValueError, match="strictly positive"):
        build_twin({"u": u - 3.0, "pressure": pressure}, "power_law", target="pressure", inputs=["u"])


def test_the_metrics_are_measured_on_the_holdout_only():
    """The parameters come from the clean rows; the last 30 % of a 200-row record reads 2 % high, so every metric
    has a closed form on that holdout and a leaked row would move it."""
    record = _gain_record(n=200)
    record["y"] = record["y"].copy()
    n_holdout = 60                                          # holdout_fraction 0.3 of a 200-row record
    record["y"][-n_holdout:] *= 1.02
    twin = build_twin(record, "stationary_gain", target="y", inputs=["u"])

    assert twin.params["gain"] == pytest.approx(GAIN, rel=1e-12)        # the corrupted rows fitted nothing
    observed = record["y"][-n_holdout:]
    predicted = np.asarray(twin.predict({"u": record["u"][-n_holdout:]}).values)
    residual = observed - predicted
    assert twin.validation.n_holdout == n_holdout
    assert twin.validation.n_fit + twin.validation.n_calibration + n_holdout == 200
    assert twin.validation.rmse == pytest.approx(float(np.sqrt(np.mean(residual**2))), rel=1e-12)
    assert twin.validation.mape_median == pytest.approx(100.0 * 0.02 / 1.02, rel=1e-12)
    ss_tot = float(np.sum((observed - observed.mean()) ** 2))
    assert twin.validation.r2 == pytest.approx(1.0 - float(np.sum(residual**2)) / ss_tot, rel=1e-12)


def test_the_conformal_interval_covers_the_level_it_declares():
    rng = np.random.default_rng(11)
    sigma = 0.5                                             # bar, the sensor noise
    u = rng.uniform(10.0, 20.0, 3000)
    y = GAIN_LEVEL + GAIN * (u - GAIN_U0) + sigma * rng.standard_normal(u.size)
    twin = build_twin({"u": u, "y": y}, "stationary_gain", target="y", inputs=["u"], level=0.9)
    # the 90 % quantile of |N(0, sigma)| is sigma * Phi^-1(0.95); the conformal width estimates it without a
    # Gaussian assumption, so it lands close to it
    assert twin.validation.half_width == pytest.approx(sigma * float(norm.ppf(0.95)), rel=0.15)
    assert twin.validation.conformal_valid
    assert twin.validation.coverage >= 0.85                 # what the level promised, on rows it never saw
    assert twin.validation.half_width > 0.0


def test_every_prediction_outside_the_calibration_range_is_flagged():
    twin = build_twin(_gain_record(), "stationary_gain", target="y", inputs=["u"])
    assert not twin.predict({"u": 15.0}).extrapolated.any()
    beyond = twin.predict({"u": 25.0})                      # past the plant's operating range
    assert beyond.extrapolated.all() and beyond.outside["u"].all()
    assert beyond.values[0] == pytest.approx(GAIN_LEVEL + GAIN * (25.0 - GAIN_U0), rel=1e-12)  # answered, flagged
    assert twin.predict({"u": 5.0}).extrapolated.all()
    assert list(twin.predict({"u": [12.0, 13.0, 21.0]}).extrapolated) == [False, False, True]
    # the envelope is the calibration range: the holdout (the last 30 % of the record) never widened it
    assert twin.envelope.lo["u"] == pytest.approx(10.0, abs=1e-9)
    assert twin.envelope.hi["u"] < 20.0


def test_a_multi_input_scenario_flags_the_input_that_left_the_envelope():
    rng = np.random.default_rng(23)
    u1, u2 = rng.uniform(0.0, 10.0, 400), rng.uniform(-5.0, 5.0, 400)
    twin = build_twin({"u1": u1, "u2": u2, "flow": 1.5 + 2.0 * u1 - 0.75 * u2}, "linear",
                      target="flow", inputs=["u1", "u2"])
    prediction = twin.predict({"u1": 5.0, "u2": [0.0, 50.0]})
    assert list(prediction.extrapolated) == [False, True]
    assert list(prediction.outside["u1"]) == [False, False]
    assert list(prediction.outside["u2"]) == [False, True]
    with pytest.raises(ValueError, match="missing from the scenario"):
        twin.predict({"u1": 5.0})


def test_the_envelope_margin_widens_both_ends_by_a_fraction_of_the_range():
    record = _gain_record()
    tight = build_twin(record, "stationary_gain", target="y", inputs=["u"])
    lo, hi = tight.envelope.bounds("u")
    wide = build_twin(record, "stationary_gain", target="y", inputs=["u"], envelope_margin=0.25)
    span = hi - lo
    assert not wide.envelope.outside({"u": hi + 0.2 * span})["u"][0]
    assert wide.envelope.outside({"u": hi + 0.3 * span})["u"][0]
    assert not wide.envelope.outside({"u": lo - 0.2 * span})["u"][0]
    assert wide.envelope.outside({"u": lo - 0.3 * span})["u"][0]


def test_the_package_reloads_and_predicts_identically_without_the_record(tmp_path):
    record = _gain_record()
    twin = build_twin(record, "stationary_gain", target="y", inputs=["u"], units={"u": "m3/h", "y": "bar"})
    scenario = {"u": np.linspace(10.5, 19.5, 7)}
    before = twin.predict(scenario)
    path = twin.save(tmp_path / "twin.json")
    assert twin.save(tmp_path / "bare").name == "bare.json"        # a path without a suffix gets the suffix

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["format"] == "pinneapple.digital_twin.package"
    assert payload["structure"] == "stationary_gain" and payload["builtin"] is True
    assert payload["params"] == twin.params                       # parameters travel as data, floats intact
    assert payload["units"] == {"u": "m3/h", "y": "bar"}
    assert "records" not in payload and path.stat().st_size < 4096  # no row of the record inside the package
    assert payload["usable"] is True

    record.clear()                                                 # nothing left to recompute from
    reloaded = load_twin(path)
    after = reloaded.predict(scenario)
    assert np.array_equal(after.values, before.values)             # bit for bit, not approximately
    assert np.array_equal(after.lower, before.lower) and np.array_equal(after.upper, before.upper)
    assert list(after.extrapolated) == list(before.extrapolated)
    assert reloaded.validation == twin.validation
    assert reloaded.envelope == twin.envelope


def test_a_second_interpreter_predicts_from_the_file_alone(tmp_path):
    twin = build_twin(_gain_record(), "stationary_gain", target="y", inputs=["u"])
    assert twin.save(tmp_path / "twin.json").is_file()
    script = ("import json\n"
              "from pinneapple_systems.digital_twin.builder import load_twin\n"
              "package = load_twin('twin.json')\n"
              "print(json.dumps(package.predict({'u': [10.5, 15.0, 19.5]}).values.tolist()))\n")
    done = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": str(REPO_ROOT)}, timeout=300)
    assert done.returncode == 0, done.stderr
    here = twin.predict({"u": np.array([10.5, 15.0, 19.5])}).values
    assert json.loads(done.stdout) == pytest.approx(list(here), rel=1e-15)


def test_a_user_structure_is_calibrated_and_travels_as_parameters_only(tmp_path):
    u = np.linspace(0.0, 4.0, 120)
    record = {"t": u, "y": 2.5 * np.exp(0.4 * u)}                  # hours, and the target it drives
    twin = build_twin(record, EXPONENTIAL, target="y", inputs=["t"])
    assert twin.params["scale"] == pytest.approx(2.5, rel=1e-9)
    assert twin.params["rate"] == pytest.approx(0.4, rel=1e-9)
    assert twin.validation.rmse == pytest.approx(0.0, abs=1e-9)
    path = twin.save(tmp_path / "twin.json")
    assert json.loads(path.read_text(encoding="utf-8"))["builtin"] is False
    with pytest.raises(ValueError, match="user-defined structure"):
        TwinPackage.load(path)
    with pytest.raises(ValueError, match="different model"):          # a built-in of another name is not it
        TwinPackage.load(path, structure=STRUCTURES["linear"])
    again = TwinPackage.load(path, structure=EXPONENTIAL)
    assert np.array_equal(again.predict({"t": u[:5]}).values, twin.predict({"t": u[:5]}).values)


def test_a_user_function_without_parameters_is_used_as_the_model():
    def measured_gain(columns):
        return 1.0 + 0.5 * columns["u"]

    u = np.linspace(0.0, 10.0, 60)
    twin = build_twin({"u": u, "y": measured_gain({"u": u})}, measured_gain, target="y", inputs=["u"])
    assert twin.params == {} and twin.structure_name == "measured_gain"
    assert twin.validation.rmse == pytest.approx(0.0, abs=1e-12)
    assert twin.validation.r2 == pytest.approx(1.0, abs=1e-12)


def test_a_structure_that_does_not_reproduce_the_record_is_not_published_as_usable():
    rng = np.random.default_rng(3)
    u = rng.uniform(0.0, 10.0, 300)
    twin = build_twin({"u": u, "y": rng.standard_normal(u.size)}, "linear", target="y", inputs=["u"])
    assert twin.validation.r2 < MIN_R2_TO_PUBLISH
    assert twin.usable is False and twin.to_dict()["usable"] is False


def test_the_package_drives_a_digital_twin_loop():
    twin = build_twin(_gain_record(), "stationary_gain", target="y", inputs=["u"])
    model = twin.as_model()
    assert model(np.array([[12.0]]))[0, 0] == pytest.approx(GAIN_LEVEL, rel=1e-12)
    grid = np.array([11.0, 12.0, 13.0, 30.0])               # bar readings; the last point leaves the envelope
    runtime = DigitalTwin(model, field_names=["y"], coord_names=["u"],
                          config=DigitalTwinConfig(device="cpu", update_interval=0.02))
    runtime.set_domain_coords({"u": grid})
    runtime.start()
    time.sleep(0.3)
    runtime.stop()
    assert np.allclose(runtime.state.fields["y"], twin.predict({"u": grid}).values, rtol=1e-6)
    assert model.last is not None
    assert list(model.last.extrapolated) == [False, False, False, True]


def test_a_record_the_builder_cannot_use_is_refused_with_the_reason():
    with pytest.raises(ValueError, match="too short"):
        build_twin({"u": np.arange(5.0), "y": np.arange(5.0)}, "linear", target="y", inputs=["u"])
    gap = _gain_record()
    gap["y"] = gap["y"].copy()
    gap["y"][7] = np.nan
    with pytest.raises(ValueError, match="missing or infinite"):
        build_twin(gap, "linear", target="y", inputs=["u"])
    with pytest.raises(ValueError, match="unknown structure"):
        build_twin(_gain_record(), "quadratic", target="y", inputs=["u"])
    record = _gain_record()
    with pytest.raises(ValueError, match="takes 1 input"):
        build_twin({"u": record["u"], "v": record["u"], "y": record["y"]}, "stationary_gain",
                   target="y", inputs=["u", "v"])
    with pytest.raises(ValueError, match="listed among the inputs"):
        build_twin(record, "stationary_gain", target="u", inputs=["u"])
