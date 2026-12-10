"""Tabular surrogates: many targets, categorical columns, missing values and a reproducible seed (#1951).

The behaviour worth pinning down is the behaviour that silently degrades a table: a second target quietly ignored, a
category encoded one way at training and another way at inference, an unknown category raising instead of arriving
as "unknown", and a seed that the metadata claims and the model did not receive.
"""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_estimators import TabularEstimator, available_families
from pinneapple_estimators.tabular import FAMILIES, make_backend


def _thermal(n=200, seed=4):
    """A small heat-sink table: geometry and flow in, thermal resistance and pressure drop out."""
    rng = np.random.default_rng(seed)
    fin_h = rng.uniform(8.0, 20.0, n)              # mm
    pitch = rng.uniform(2.0, 6.0, n)               # mm
    velocity = rng.uniform(0.5, 5.0, n)            # m/s
    X = np.column_stack([fin_h, pitch, velocity])
    resistance = 0.9 / (1.0 + 0.4 * velocity) + 0.02 * pitch / (fin_h / 10.0)
    pressure = 12.0 * velocity ** 2 / (1.0 + pitch / 3.0)
    return X, np.column_stack([resistance, pressure])


def test_hist_is_available_with_no_optional_dependency():
    """The default family has to work on a bare install, or the package is unusable without extras."""
    assert FAMILIES["hist"] is None
    assert available_families()["hist"]


def test_every_target_gets_its_own_model_and_the_manifest_says_so():
    X, y = _thermal()
    est = TabularEstimator("hist", seed=11, target_names=("Rth", "dP"),
                           target_units={"Rth": "K/W", "dP": "Pa"}).fit(X, y)
    assert est.metadata.notes["output_mode"] == "one_estimator_per_target"
    assert len(est._models) == 2
    assert est.predict(X).shape == (len(X), 2)


def test_the_surrogate_learns_the_table_rather_than_a_constant():
    X, y = _thermal()
    est = TabularEstimator("hist", seed=5).fit(X[:150], y[:150])
    prediction = est.predict(X[150:])
    truth = y[150:]
    relative = np.linalg.norm(prediction - truth) / np.linalg.norm(truth)
    constant = np.linalg.norm(y[:150].mean(axis=0) - truth) / np.linalg.norm(truth)
    assert relative < constant / 3.0, (relative, constant)      # it learnt the table, not its mean
    assert relative < 0.15, relative                            # and the table is a pressure ratio, which is hard


def test_the_same_seed_gives_the_same_predictions_and_a_different_one_does_not_have_to():
    X, y = _thermal(120)
    a = TabularEstimator("hist", seed=3).fit(X, y).predict(X[:10])
    b = TabularEstimator("hist", seed=3).fit(X, y).predict(X[:10])
    assert np.array_equal(a, b)


def test_categories_are_encoded_once_and_an_unseen_one_arrives_as_unknown():
    rng = np.random.default_rng(0)
    n = 120
    alloy = rng.integers(0, 3, n).astype(float)          # 0, 1, 2
    X = np.column_stack([alloy, rng.uniform(1.0, 5.0, n)])
    y = np.column_stack([alloy * 10.0 + X[:, 1]])
    est = TabularEstimator("hist", seed=1, categorical_features=[0]).fit(X, y)
    assert est.metadata.notes["categorical_levels"] == {"0": 3}
    unseen = np.array([[7.0, 2.0], [1.0, 2.0]])          # 7 was never in the training set
    out = est.predict(unseen)
    assert np.isfinite(out).all()
    assert est._categories[0] == [0.0, 1.0, 2.0]


def test_a_missing_value_is_imputed_with_statistics_fitted_on_the_training_rows():
    X, y = _thermal(80)
    X[3, 1] = np.nan
    est = TabularEstimator("hist", seed=2).fit(X, y)
    assert np.isfinite(est.predict(np.array([[15.0, np.nan, 2.0]]))).all()
    assert est.metadata.notes["imputed"] is True


def test_a_target_with_too_few_finite_rows_is_refused_with_the_count():
    X, y = _thermal(40)
    y = y.copy()
    y[:38, 1] = np.nan
    with pytest.raises(ValueError, match="too few to fit"):
        TabularEstimator("hist", seed=1).fit(X, y)


def test_feature_importance_is_normalised_or_honestly_absent():
    X, y = _thermal(150)
    importance = TabularEstimator("hist", seed=1, feature_names=("h", "p", "v")).fit(X, y).feature_importance()
    if importance is not None:
        assert set(importance) == {"h", "p", "v"}
        assert abs(sum(importance.values()) - 1.0) < 1e-9


@pytest.mark.parametrize("family", [f for f, ok in available_families().items() if ok and f != "hist"])
def test_an_installed_booster_round_trips_through_save_and_load(family, tmp_path):
    X, y = _thermal(90)
    est = TabularEstimator(family, seed=6).fit(X, y)
    back = TabularEstimator.load(est.save(tmp_path / family))
    assert np.allclose(back.predict(X), est.predict(X))


def test_a_booster_that_is_not_installed_names_the_extra_instead_of_failing_at_the_import():
    missing = [f for f, ok in available_families().items() if not ok]
    if not missing:
        pytest.skip("every booster is installed here")
    with pytest.raises(ImportError, match="pinneapple\\[ml\\]"):
        make_backend(missing[0], seed=1)


def test_an_unknown_family_is_refused_at_construction_not_at_fit_time():
    with pytest.raises(ValueError, match="unknown tabular family"):
        TabularEstimator("gradient_magic")
