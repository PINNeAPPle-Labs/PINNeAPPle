"""The behaviour every adapter shares, so that an adapter is only the part that is actually backend-specific.

:class:`BaseEstimator` holds the fitted flag, the metadata assembled at ``fit`` time, the shape rules on ``X`` and
``y``, and the save/load round trip. What an adapter writes is ``_fit`` and ``_predict`` -- two methods, with the
backend's objects inside them and nothing of the protocol outside them.
"""
from __future__ import annotations

import datetime as _dt
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import protocol
from .protocol import EstimatorCapabilities, EstimatorMetadata


class BaseEstimator:
    """The shared half of every adapter.

    Subclasses set :attr:`kind` and :attr:`default_capabilities` and implement :meth:`_fit` and :meth:`_predict`.
    ``fit`` is not overridden: it normalises the data, calls ``_fit``, then records the metadata from the shapes it
    actually saw, which is why an adapter cannot report target names that do not match its output.
    """

    kind = "estimator"
    version = "1"
    default_capabilities = EstimatorCapabilities()

    def __init__(self, *, seed: int | None = None, feature_names: Sequence[str] | None = None,
                 target_names: Sequence[str] | None = None,
                 feature_units: Mapping[str, str] | None = None,
                 target_units: Mapping[str, str] | None = None) -> None:
        self.seed = seed
        self._feature_names = tuple(feature_names or ())
        self._target_names = tuple(target_names or ())
        self._feature_units = dict(feature_units or {})
        self._target_units = dict(target_units or {})
        self._fitted = False
        self._metadata: EstimatorMetadata | None = None
        self._n_outputs: int = 1

    # ── declared by the subclass ────────────────────────────────────────────────────────────────────────
    @property
    def capabilities(self) -> EstimatorCapabilities:
        return self.default_capabilities

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def _predict(self, X: np.ndarray) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    # ── the protocol ───────────────────────────────────────────────────────────────────────────────────
    def fit(self, X: Any, y: Any, **kwargs: Any) -> BaseEstimator:
        Xa = _as_matrix(X, "X")
        ya = _as_targets(y, "y")
        if Xa.shape[0] != ya.shape[0]:
            raise ValueError(f"X has {Xa.shape[0]} rows and y has {ya.shape[0]}: fit needs them paired")
        self._n_outputs = ya.shape[1]
        if self._target_names and len(self._target_names) != self._n_outputs:
            raise ValueError(f"{len(self._target_names)} target names were declared for {self._n_outputs} columns "
                             f"of y; name them or leave the names to be generated")
        self._fit(Xa, ya)
        self._fitted = True
        self._metadata = EstimatorMetadata(
            kind=self.kind, version=self.version,
            feature_names=self._feature_names or tuple(f"x{i}" for i in range(Xa.shape[1])),
            target_names=self._target_names or tuple(f"y{i}" for i in range(self._n_outputs)),
            feature_units={k: v for k, v in self._feature_units.items() if k in self._feature_names},
            target_units={k: v for k, v in self._target_units.items() if k in self._target_names},
            seed=self.seed, trained_at=_dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            notes=self._notes())
        return self

    def predict(self, X: Any) -> np.ndarray:
        self._require_fitted()
        out = np.asarray(self._predict(_as_matrix(X, "X")), dtype=np.float64)
        if out.ndim == 1:
            out = out.reshape(-1, 1)
        if out.shape[1] != self._n_outputs:
            raise RuntimeError(f"{self.kind} returned {out.shape[1]} outputs for a model fitted on "
                               f"{self._n_outputs}; the shape must not depend on the input")
        return out

    @property
    def metadata(self) -> EstimatorMetadata:
        if self._metadata is None:
            return EstimatorMetadata(kind=self.kind, version=self.version, seed=self.seed,
                                     feature_names=self._feature_names, target_names=self._target_names,
                                     feature_units=self._feature_units, target_units=self._target_units)
        return self._metadata

    def save(self, path: str | Path) -> Path:
        self._require_fitted()
        return protocol.save(self, path)

    @classmethod
    def load(cls, path: str | Path) -> BaseEstimator:
        loaded = protocol.load(path)
        if not isinstance(loaded, cls):
            raise TypeError(f"{path} holds a {type(loaded).__name__}, not a {cls.__name__}")
        return loaded

    # ── helpers for the subclass ───────────────────────────────────────────────────────────────────────
    def _notes(self) -> dict[str, Any]:
        """Backend-specific facts worth keeping in the manifest (hyper-parameters, iterations...)."""
        return {}

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError(f"this {self.kind} has not been fitted: call fit(X, y) before predict")

    def __repr__(self) -> str:
        state = "fitted" if self._fitted else "unfitted"
        return f"<{type(self).__name__} {state} outputs={self._n_outputs} seed={self.seed}>"


def _as_matrix(X: Any, name: str) -> np.ndarray:
    a = np.asarray(X, dtype=np.float64)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    if a.ndim != 2:
        raise ValueError(f"{name} must be 2-D (n_samples, n_features); got shape {a.shape}")
    if a.shape[0] == 0:
        raise ValueError(f"{name} is empty")
    return a


def _as_targets(y: Any, name: str) -> np.ndarray:
    a = np.asarray(y, dtype=np.float64)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    if a.ndim != 2:
        raise ValueError(f"{name} must be 1-D or 2-D; got shape {a.shape}")
    return a
