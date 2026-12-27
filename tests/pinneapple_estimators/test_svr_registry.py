"""Named support-vector regression uses the existing estimator contract (#4026)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from pinneapple_estimators import (
    EstimatorCapabilities,
    EstimatorRegistry,
    SklearnEstimator,
    load,
    protocol,
)


def test_svr_registration_reports_dependency_and_capabilities():
    entry = EstimatorRegistry.describe()["svr"]
    expected = EstimatorCapabilities(multi_output=True)
    assert entry["requires"] == ["sklearn"]
    assert entry["capabilities"] == expected.to_dict()
    assert not entry["takes_arguments"]
    assert entry["available"] == ("svr" in EstimatorRegistry.available())
    assert entry["available"] == ("svr" in EstimatorRegistry.constructible())


def test_svr_missing_sklearn_is_reported(monkeypatch):
    import_module = protocol.importlib.import_module

    def without_sklearn(name, *args, **kwargs):
        if name == "sklearn":
            raise ModuleNotFoundError("simulated unavailable sklearn")
        return import_module(name, *args, **kwargs)

    monkeypatch.setattr(protocol.importlib, "import_module", without_sklearn)
    assert not EstimatorRegistry.describe()["svr"]["available"]
    assert "svr" not in EstimatorRegistry.available()
    assert "svr" not in EstimatorRegistry.constructible()
    with pytest.raises(ImportError, match="the 'svr' estimator needs sklearn"):
        EstimatorRegistry.create("svr")


def test_named_svr_scalar_regression_round_trip(tmp_path):
    pytest.importorskip("sklearn")
    from sklearn.svm import SVR

    X = np.linspace(-1.0, 1.0, 41).reshape(-1, 1)
    y = np.sin(X[:, 0])
    query = np.array([[-0.85], [-0.35], [0.15], [0.65]])
    estimator = EstimatorRegistry.create(
        "svr", feature_names=("x",), target_names=("y",),
        feature_units={"x": "1"}, target_units={"y": "1"},
    )
    assert isinstance(estimator, SklearnEstimator)
    assert estimator.capabilities == EstimatorRegistry.capabilities("svr")
    assert not estimator.capabilities.uncertainty
    assert estimator.predict_std(query) is None
    with pytest.raises(RuntimeError, match="has not been fitted"):
        estimator.predict(query)

    assert estimator.fit(X, y) is estimator
    predicted = estimator.predict(query)
    direct = SVR().fit(X, y).predict(query)
    assert predicted.shape == (len(query), 1)
    np.testing.assert_allclose(predicted[:, 0], direct)
    assert estimator.predict_std(query) is None
    assert estimator.metadata.notes["estimator"] == "SVR"
    assert estimator.metadata.notes["output_mode"] == "one_estimator_per_output"

    path = estimator.save(tmp_path / "svr")
    manifest = json.loads((path / "estimator.json").read_text(encoding="utf-8"))
    assert manifest["capabilities"]["uncertainty"] is False
    assert manifest["metadata"]["notes"]["estimator"] == "SVR"
    restored = load(path)
    assert isinstance(restored, SklearnEstimator)
    assert restored.metadata.target_names == ("y",)
    assert restored.metadata.feature_names == ("x",)
    assert restored.metadata.target_units == {"y": "1"}
    assert restored.metadata.feature_units == {"x": "1"}
    assert restored.capabilities == estimator.capabilities
    assert restored.predict_std(query) is None
    np.testing.assert_allclose(restored.predict(query), predicted)


def test_named_svr_multioutput_regression_round_trip(tmp_path):
    pytest.importorskip("sklearn")
    from sklearn.svm import SVR

    X = np.linspace(-1.0, 1.0, 21).reshape(-1, 1)
    y = np.column_stack((np.sin(X[:, 0]), np.square(X[:, 0])))
    query = np.array([[-0.85], [-0.35], [0.15], [0.65]])
    estimator = EstimatorRegistry.create(
        "svr", feature_names=("x",), target_names=("sine", "square"),
    )

    assert estimator.fit(X, y) is estimator
    predicted = estimator.predict(query)
    expected = np.column_stack(
        [SVR().fit(X, y[:, column]).predict(query) for column in range(y.shape[1])]
    )
    assert predicted.shape == (len(query), y.shape[1])
    assert not np.allclose(expected[:, 0], expected[:, 1])
    np.testing.assert_allclose(predicted, expected)
    assert estimator.capabilities == EstimatorRegistry.capabilities("svr")
    assert estimator.metadata.notes["output_mode"] == "one_estimator_per_output"
    assert estimator.predict_std(query) is None

    restored = load(estimator.save(tmp_path / "multioutput-svr"))
    assert restored.metadata.target_names == ("sine", "square")
    assert restored.metadata.notes["output_mode"] == "one_estimator_per_output"
    assert restored.capabilities == estimator.capabilities
    assert restored.predict_std(query) is None
    np.testing.assert_allclose(restored.predict(query), expected)
