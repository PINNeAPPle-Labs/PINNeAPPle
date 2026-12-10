"""The estimator contract itself: what every backend must satisfy, and what the registry promises (#1950).

The tests here are about the protocol, not about accuracy. They ask the questions a caller relies on when it treats
a random forest and a network as the same object -- is a prediction always two-dimensional, does ``fit`` return the
estimator, does an unfitted one refuse, does a save/load round trip give the same numbers, does the metadata describe
the shapes that actually came back -- and they run them over every family this machine can build, not just over the
two that are easiest to construct.
"""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_estimators import (
    EstimatorCapabilities,
    EstimatorMetadata,
    EstimatorRegistry,
    SklearnEstimator,
    TabularEstimator,
    check_estimator,
    describe,
    load,
)


def _data(n=120, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.1, 2.0, size=(n, 3))
    y = np.column_stack([2.0 * X[:, 0] + 0.3 * X[:, 0] * X[:, 1], X[:, 2] ** 2])
    return X, y


# ── the protocol ────────────────────────────────────────────────────────────────────────────────────────────
def test_a_single_target_still_comes_back_as_a_column():
    """``(n,)`` for one target and ``(n, k)`` for two is the shape change that breaks the second target."""
    X, y = _data()
    est = TabularEstimator("hist", seed=1).fit(X, y[:, :1])
    assert est.predict(X).shape == (len(X), 1)


def test_fit_returns_self_so_construction_and_training_read_as_one_expression():
    X, y = _data()
    est = TabularEstimator("hist", seed=1)
    assert est.fit(X, y) is est


def test_predict_before_fit_refuses_instead_of_inventing_a_number():
    X, _ = _data()
    with pytest.raises(RuntimeError, match="has not been fitted"):
        TabularEstimator("hist").predict(X)


def test_the_metadata_describes_the_shapes_that_actually_came_back():
    X, y = _data()
    est = TabularEstimator("hist", seed=7, feature_names=("v", "L", "T"), target_names=("drag", "load"),
                           feature_units={"v": "m/s"}, target_units={"drag": "N"}).fit(X, y)
    meta = est.metadata
    assert meta.target_names == ("drag", "load") and meta.feature_names == ("v", "L", "T")
    assert meta.target_units == {"drag": "N"} and meta.seed == 7 and meta.kind == "tabular"
    assert est.predict(X).shape == (len(X), 2)


def test_a_target_name_count_that_disagrees_with_the_data_is_refused():
    X, y = _data()
    with pytest.raises(ValueError, match="target names were declared"):
        TabularEstimator("hist", target_names=("only",)).fit(X, y)


def test_a_unit_for_a_column_that_does_not_exist_is_refused():
    with pytest.raises(ValueError, match="units declared for targets that do not exist"):
        EstimatorMetadata(kind="x", target_names=("a",), target_units={"b": "N"})


def test_save_and_load_round_trip_the_predictions_and_the_names(tmp_path):
    X, y = _data()
    est = TabularEstimator("hist", seed=2, target_names=("a", "b")).fit(X, y)
    path = est.save(tmp_path / "model")
    back = TabularEstimator.load(path)
    assert np.allclose(back.predict(X), est.predict(X))
    assert back.metadata.target_names == ("a", "b")


def test_a_directory_with_weights_but_no_manifest_is_refused(tmp_path):

    X, y = _data()
    path = TabularEstimator("hist", seed=2).fit(X, y).save(tmp_path / "model")
    (path / "estimator.json").unlink()
    with pytest.raises(FileNotFoundError, match="no estimator.json"):
        load(path)


def test_describe_states_the_capabilities_it_does_not_have():
    X, y = _data()
    text = describe(TabularEstimator("hist", seed=1).fit(X, y))
    assert "cannot: differentiable" in text
    assert "not a verification" in text          # the sentence that keeps a fitted model a candidate


# ── the registry ────────────────────────────────────────────────────────────────────────────────────────────
def test_the_registry_lists_what_this_machine_can_build_and_why_not_the_rest():
    described = EstimatorRegistry.describe()
    assert "hist" in described and described["hist"]["requires"] == [] and described["hist"]["available"]
    for booster in ("xgboost", "lightgbm", "catboost"):
        assert described[booster]["requires"] == [booster]
    assert set(EstimatorRegistry.available()) <= set(EstimatorRegistry.names())


def test_a_family_whose_package_is_missing_says_which_package_and_which_alternative():
    if EstimatorRegistry.describe()["xgboost"]["available"]:
        pytest.skip("xgboost is installed here, so the refusal cannot be observed")
    with pytest.raises(ImportError, match="pip install pinneapple\\[ml\\]"):
        EstimatorRegistry.create("xgboost")


def test_an_unknown_family_lists_the_ones_that_exist():
    with pytest.raises(ValueError, match="unknown estimator"):
        EstimatorRegistry.create("fortune_teller")


def test_registering_the_same_name_twice_is_refused():
    with pytest.raises(ValueError, match="already registered"):
        EstimatorRegistry.register("hist", TabularEstimator)


# ── the compatibility suite over every available family ────────────────────────────────────────────────────
@pytest.mark.parametrize("family", sorted(EstimatorRegistry.constructible()))
def test_every_available_family_passes_the_compatibility_suite(family, tmp_path):
    X, y = _data(60)
    est = EstimatorRegistry.create(family, seed=3)
    problems = check_estimator(est, X, y)
    assert problems == [], problems


# ── the adapters ───────────────────────────────────────────────────────────────────────────────────────────
def test_the_sklearn_adapter_fits_one_estimator_per_target_when_the_backend_is_single_output():
    from sklearn.svm import SVR

    X, y = _data()
    est = SklearnEstimator(SVR(C=10.0), target_names=("a", "b")).fit(X, y)
    assert est.metadata.notes["output_mode"] == "one_estimator_per_output"
    assert est.predict(X).shape == (len(X), 2)


def test_the_sklearn_adapter_reports_uncertainty_only_when_the_backend_offers_it():
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.linear_model import Ridge

    X, y = _data(40)
    gp = SklearnEstimator(GaussianProcessRegressor(normalize_y=True)).fit(X, y[:, 0])
    assert gp.capabilities.uncertainty and gp.predict_std(X).shape == (len(X), 1)
    ridge = SklearnEstimator(Ridge()).fit(X, y[:, 0])
    assert not ridge.capabilities.uncertainty and ridge.predict_std(X) is None


def test_a_categorical_column_with_fractional_values_is_refused_rather_than_guessed():
    from sklearn.linear_model import Ridge

    X, y = _data()
    X[0, 1] = 1.5
    with pytest.raises(ValueError, match="declared categorical and holds non-integer values"):
        SklearnEstimator(Ridge(), categorical_features=[1]).fit(X, y)


def test_the_torch_adapter_refuses_a_tuple_output_instead_of_guessing_which_entry_is_the_answer():
    torch = pytest.importorskip("torch")
    from pinneapple_estimators import TorchEstimator

    class TwoHeads(torch.nn.Module):
        def forward(self, x):
            return x.sum(dim=1), x.sum(dim=1)

    est = TorchEstimator(TwoHeads(), trainable=False)
    X, y = _data(8)
    est.fit(X, y)
    with pytest.raises(TypeError, match="Pass predict_fn="):
        est.predict(X)


def test_the_torch_adapter_batches_and_matches_the_module_on_the_whole_array():
    torch = pytest.importorskip("torch")
    from pinneapple_estimators import TorchEstimator

    class Linear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(3, 2)

        def forward(self, x):
            return self.lin(x)

    torch.manual_seed(0)
    module = Linear()
    est = TorchEstimator(module, trainable=False, batch_size=16, target_names=("a", "b"))
    X, y = _data(40)
    est.fit(X, y)
    expected = module(torch.as_tensor(X, dtype=torch.float32)).detach().numpy()
    assert np.allclose(est.predict(X), expected, atol=1e-6)
    assert est.capabilities.differentiable


def test_a_trainable_torch_adapter_without_a_fit_fn_says_so():
    pytest.importorskip("torch")
    import torch

    from pinneapple_estimators import TorchEstimator

    est = TorchEstimator(torch.nn.Linear(3, 2), trainable=True)
    X, y = _data(8)
    with pytest.raises(RuntimeError, match="has no fit_fn"):
        est.fit(X, y)


def test_capabilities_are_a_declaration_not_a_guess():
    X, y = _data()
    neural = EstimatorCapabilities(differentiable=True, multi_output=True)
    assert neural.to_dict()["differentiable"] is True
    tree = TabularEstimator("hist").capabilities
    assert tree.differentiable is False and tree.multi_output is True
