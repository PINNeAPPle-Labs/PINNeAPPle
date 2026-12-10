"""The scikit-learn adapter: any estimator with ``fit``/``predict`` becomes a PINNeAPPle estimator (#1950).

scikit-learn is the one classical backend that is already a declared dependency, and its estimator API is the widest
one there is. Wrapping it is what lets a random forest, a ridge response surface and a gradient booster sit in the
same registry as a network without the library owning a training loop for any of them.

Uncertainty is taken where scikit-learn offers it: an estimator whose ``predict`` accepts ``return_std`` (the Gaussian
processes) is asked for it in :meth:`predict_std`, and one that does not says so through
:attr:`capabilities.uncertainty` instead of returning a zero that would be read as a confident answer.
"""
from __future__ import annotations

import inspect
from collections.abc import Sequence
from typing import Any

import numpy as np

from ..base import BaseEstimator, _as_matrix
from ..protocol import EstimatorCapabilities


class SklearnEstimator(BaseEstimator):
    """``estimator`` is any scikit-learn regressor with ``fit(X, y)`` and ``predict(X)``.

    A multi-output estimator (one that natively returns ``(n, k)``) is used as it is. One that only accepts a single
    target is wrapped in one copy per output, so ``capabilities.multi_output`` is always true and the caller never
    has to branch: which of the two happened is recorded in ``metadata.notes["output_mode"]``.
    """

    kind = "sklearn"
    default_capabilities = EstimatorCapabilities(
        differentiable=False, multi_output=True, uncertainty=False, categorical=False,
        incremental=True, batch_predict=True)

    def __init__(self, estimator: Any, *, seed: int | None = None,
                 feature_names: Sequence[str] | None = None, target_names: Sequence[str] | None = None,
                 feature_units: dict[str, str] | None = None, target_units: dict[str, str] | None = None,
                 categorical_features: Sequence[int] = ()) -> None:
        super().__init__(seed=seed, feature_names=feature_names, target_names=target_names,
                         feature_units=feature_units, target_units=target_units)
        self.estimator = _seeded(estimator, seed)
        self.categorical_features = tuple(int(i) for i in categorical_features)
        self._outputs: list[Any] = []
        self._native_multi = False

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        if self.categorical_features:
            self._check_categorical(X)
        if self._n_outputs == 1:
            self._outputs = [_clone(self.estimator).fit(X, y[:, 0])]
            self._native_multi = False
            return
        try:
            self._outputs = [_clone(self.estimator).fit(X, y)]
            self._native_multi = True
        except Exception:                       # noqa: BLE001 - the estimator said it cannot take (n, k)
            self._outputs = [_clone(self.estimator).fit(X, y[:, j]) for j in range(y.shape[1])]
            self._native_multi = False

    def _predict(self, X: np.ndarray) -> np.ndarray:
        if self._native_multi:
            return np.asarray(self._outputs[0].predict(X), dtype=np.float64).reshape(len(X), -1)
        return np.column_stack([np.asarray(m.predict(X), dtype=np.float64) for m in self._outputs])

    def predict_std(self, X: Any) -> np.ndarray | None:
        """The predictive standard deviation when the wrapped estimator provides one, else ``None``.

        ``None`` rather than zeros: an unavailable uncertainty that reads as ``0.0`` is a claim of certainty.
        """
        if not self.capabilities.uncertainty:
            return None
        Xa = _as_matrix(X, "X")
        if self._native_multi or len(self._outputs) != 1:
            return None
        model = self._outputs[0]
        try:
            _, std = model.predict(Xa, return_std=True)
        except Exception:                       # noqa: BLE001
            return None
        return np.asarray(std, dtype=np.float64).reshape(-1, 1)

    @property
    def capabilities(self) -> EstimatorCapabilities:
        supports_std = "return_std" in inspect.signature(
            getattr(self.estimator, "predict", lambda **_: None)).parameters
        return EstimatorCapabilities(
            differentiable=False, multi_output=True, uncertainty=bool(supports_std),
            categorical=bool(self.categorical_features), incremental=hasattr(self.estimator, "partial_fit"),
            batch_predict=True)

    def _notes(self) -> dict[str, Any]:
        return {"output_mode": "native_multioutput" if self._native_multi else "one_estimator_per_output",
                "estimator": type(self.estimator).__name__,
                "params": _safe_params(self.estimator),
                "categorical_features": list(self.categorical_features)}

    def _check_categorical(self, X: np.ndarray) -> None:
        for index in self.categorical_features:
            if index >= X.shape[1]:
                raise ValueError(f"categorical feature {index} is out of range for {X.shape[1]} columns")
            column = X[:, index]
            if not np.all(np.equal(np.mod(column, 1), 0)):
                raise ValueError(
                    f"column {index} is declared categorical and holds non-integer values. Encode it (an "
                    "ordinal/one-hot encoder inside the wrapped sklearn Pipeline) before fitting: this adapter "
                    "does not guess an encoding, because the guess would be in the training set only.")


def _seeded(estimator: Any, seed: int | None) -> Any:
    """Give the estimator the seed the metadata will claim, when it takes one and has none."""
    if seed is None or not hasattr(estimator, "get_params"):
        return estimator
    params = estimator.get_params()
    if "random_state" in params and params["random_state"] is None:
        try:
            estimator.set_params(random_state=seed)
        except Exception:                       # noqa: BLE001
            pass
    return estimator


def _clone(estimator: Any) -> Any:
    try:
        from sklearn.base import clone
        return clone(estimator)
    except Exception:                           # noqa: BLE001
        import copy
        return copy.deepcopy(estimator)


def _safe_params(estimator: Any) -> dict[str, Any]:
    try:
        params = estimator.get_params(deep=False)
    except Exception:                           # noqa: BLE001
        return {}
    return {k: v for k, v in params.items() if isinstance(v, (int, float, str, bool, type(None), tuple))}
