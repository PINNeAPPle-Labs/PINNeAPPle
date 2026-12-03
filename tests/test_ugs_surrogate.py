"""The UGS surrogate: the features it reads, the tensors it trains on, and what it reports.

The dataset is expensive (a reservoir simulation per scenario), so it is built once for the module at the smallest
size that still has the four splits. The operator itself is trained for one epoch: these tests are about the *plumbing*
-- the feature recovery, the shapes, the normalisation and the report -- because "a 600-epoch model reaches R² 0.99"
is a statement for the benchmark's output, not for a unit test whose answer would be a number recorded from a run.
"""
from __future__ import annotations

import copy

import numpy as np
import pytest

from pinneapple_simulation.ugs.benchmark import generate_dataset, metrics, run_benchmark
from pinneapple_simulation.ugs.surrogate import (
    FEATURES,
    build_arrays,
    predict_surrogate,
    scenario_features,
    train_surrogate,
)


@pytest.fixture(scope="module")
def dataset():
    """A small dataset with the four splits (train / validation / test / extrapolation) and its simulator answers."""
    return generate_dataset(n_scenarios=6, seed=0)


def test_the_four_features_are_the_ones_the_issue_names() -> None:
    assert FEATURES == ("withdrawal_bhp", "injection_bhp", "gradient", "wells_shut")


def test_the_features_are_read_back_from_the_schedule_that_encodes_them(dataset) -> None:
    """Every feature is recomputed here from the scenario's own periods, so a change in the extraction shows up."""
    model = dataset.model
    features = scenario_features(dataset)
    assert features.shape == (dataset.n_scenarios, 4)
    for row, scenario in enumerate(dataset.scenarios):
        withdrawal = next(p for p in scenario.schedule.periods if p.label == "withdrawal")
        injection = next(p for p in scenario.schedule.periods if p.label == "injection")
        withdraw_values = [c.value for c in withdrawal.controls.values()]
        inject_values = [c.value for c in injection.controls.values()]
        assert features[row, 0] == pytest.approx(min(withdraw_values))
        assert features[row, 1] == pytest.approx(float(np.mean(inject_values)))
        assert features[row, 2] == pytest.approx((max(withdraw_values) - min(withdraw_values)) / 2.0)
        assert features[row, 3] == pytest.approx(len(model.wells) - len(withdraw_values))


def test_the_arrays_are_the_grid_the_operator_expects(dataset) -> None:
    arrays = build_arrays(dataset)
    n_y, n_x = arrays.shape
    assert n_y * n_x == dataset.model.grid.n_cells
    assert arrays.fields.shape == (dataset.n_scenarios, len(dataset.times_days), n_y, n_x)
    scaled = (arrays.fields - arrays.field_mean) / arrays.field_scale
    assert abs(float(scaled.mean())) < 1e-5 and abs(float(scaled.std()) - 1.0) < 1e-5


def test_a_split_with_a_single_scenario_is_refused(dataset) -> None:
    """One sample cannot be trained on, and a silent zero-length loop would look like a trained model."""
    with pytest.raises(ValueError, match="at least 2"):
        train_surrogate(dataset, epochs=1, modes=2, width=4, layers=1, split="test")


def test_a_trained_surrogate_answers_in_the_shape_the_ruler_reads(dataset) -> None:
    surrogate = train_surrogate(dataset, epochs=1, modes=2, width=4, layers=1, batch_size=2)
    prediction = predict_surrogate(surrogate, dataset)
    assert prediction["pressure"].shape == dataset.pressure.shape
    assert set(prediction["well_rate"]) == {w.name for w in dataset.model.wells}
    assert prediction["well_rate"][next(iter(prediction["well_rate"]))].shape == (
        dataset.n_scenarios, len(dataset.times_days))
    scores = metrics(dataset, prediction)
    assert scores["ok"] and np.isfinite(scores["relative_l2"]) and np.isfinite(scores["r2"])


def test_the_surrogate_does_not_claim_a_mass_balance_it_does_not_enforce(dataset) -> None:
    """It predicts a field; conservation is not part of the operator, so the number is NaN rather than invented."""
    surrogate = train_surrogate(dataset, epochs=1, modes=2, width=4, layers=1, batch_size=2)
    assert np.isnan(predict_surrogate(surrogate, dataset)["mass_balance_error"])


def test_the_prediction_does_not_look_at_the_fields_it_is_scored_on(dataset) -> None:
    """The answer uses the training scales, never the statistics of the set being predicted: that is leakage."""
    surrogate = train_surrogate(dataset, epochs=1, modes=2, width=4, layers=1, batch_size=2)
    first = surrogate.fields(dataset)
    elsewhere = copy.copy(dataset)
    elsewhere.pressure = dataset.pressure * 3.0
    assert np.allclose(first, surrogate.fields(elsewhere))


def test_a_benchmark_without_a_surrogate_says_so_instead_of_quoting_a_number() -> None:
    report = run_benchmark(n_scenarios=4, surrogate_epochs=0)
    assert report["surrogate"]["present"] is False
    assert "surrogate_epochs=0" in report["surrogate"]["reason"]
    assert report["speedup"]["break_even_evaluations"] is None


def test_a_benchmark_with_a_trained_surrogate_reports_both_sides(dataset) -> None:
    """The report carries the baseline's metrics, the surrogate's, and the speed-up that counts training."""
    surrogate = train_surrogate(dataset, epochs=1, modes=2, width=4, layers=1, batch_size=2)
    report = run_benchmark(n_scenarios=6, surrogate=surrogate)
    assert report["surrogate"]["present"] is True
    assert report["surrogate"]["n_train"] >= 2
    assert "all" in report["baseline"]["metrics"]
    assert report["surrogate"]["metrics_all"]["ok"] is True
    speedup = report["speedup"]
    assert speedup["surrogate_seconds_per_scenario_inference"] > 0
    assert speedup["surrogate_seconds_per_scenario_with_training"] >= \
        speedup["surrogate_seconds_per_scenario_inference"]
