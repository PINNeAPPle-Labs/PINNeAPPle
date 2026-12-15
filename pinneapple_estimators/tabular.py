"""Tabular surrogates: a design vector in, several engineering quantities out (#1951).

Engineering tables are the opposite of a field: a few dozen rows, ten to thirty columns, several targets at once
(peak force, peak deceleration, energy absorbed), mixed units, and a few categorical columns (alloy, coating,
schedule). The families that work there are not the ones that work on a mesh, and the difference shows up in four
places this module handles rather than leaves to the caller:

**Multi-output.** The four targets of a crash case are not one vector; they have different scales and different
difficulty, and a single model that predicts them jointly is usually worse than one model per target. The default
here is one independently fitted estimator per target, which is what :mod:`pinneapple_arena.fieldbench.tabular`
already does for its benchmark, and the choice is recorded in the manifest.

**Categorical columns.** A one-hot expansion has to be the *same* expansion at training and at inference. So the
categories are learnt once at ``fit`` and reused; a value that was not seen becomes ``-1`` (an explicit "unknown"
category) instead of an exception or a silent zero.

**Missing values.** Boosting handles them natively; the others get an imputer whose statistics are fitted, not
computed from the test set.

**Reproducible seeds.** Every family is constructed with the same seed the metadata will report. A family that cannot
take one says so in ``metadata.notes`` rather than pretending.

    from pinneapple_estimators import TabularEstimator
    est = TabularEstimator("hist", target_names=("peak_force", "peak_decel"),
                           target_units={"peak_force": "N", "peak_decel": "m/s^2"}).fit(X, y)
    est.predict(X_new)                      # (n, 2)

``hist`` (scikit-learn's histogram gradient boosting) is the only family with no optional dependency, and it is the
default for that reason. ``xgboost``, ``lightgbm`` and ``catboost`` are constructed lazily: asking for one that is not
installed raises a sentence naming the package, and the registry lists what this machine can actually build.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .base import BaseEstimator
from .protocol import EstimatorCapabilities

__all__ = ["TabularEstimator", "FAMILIES", "available_families", "make_backend"]

#: family -> (python package it needs, or None for the always-available one)
FAMILIES: dict[str, str | None] = {
    "hist": None,
    "xgboost": "xgboost",
    "lightgbm": "lightgbm",
    "catboost": "catboost",
}


def available_families() -> dict[str, bool]:
    """Which tabular families this interpreter can build, without raising on the ones it cannot."""
    import importlib.util
    return {name: (pkg is None or importlib.util.find_spec(pkg) is not None) for name, pkg in FAMILIES.items()}


def make_backend(family: str, *, seed: int | None, categorical_features: Sequence[int] = (),
                 params: dict[str, Any] | None = None) -> Any:
    """Construct one unfitted scikit-learn-compatible regressor for ``family``.

    The tabular families are all "fit(X, y).predict(X)" objects, so one adapter covers them and the differences that
    matter (which columns are categorical, whether missing values are native, which parameter is the seed) are
    resolved here, once.
    """
    if family not in FAMILIES:
        raise ValueError(f"unknown tabular family '{family}'; known: {', '.join(FAMILIES)}")
    package = FAMILIES[family]
    if package is not None:
        import importlib.util
        if importlib.util.find_spec(package) is None:
            raise ImportError(
                f"the '{family}' family needs {package}, which is not installed. "
                f"`pip install pinneapple[ml]` installs the boosters; the families available without it are "
                f"{[n for n, ok in available_families().items() if ok]}.")
    params = dict(params or {})
    cats = list(categorical_features)

    if family == "hist":
        from sklearn.ensemble import HistGradientBoostingRegressor
        kwargs = dict(max_iter=300, learning_rate=0.06, max_leaf_nodes=31, random_state=seed,
                      early_stopping=False)
        if cats:
            kwargs["categorical_features"] = cats
        kwargs.update(params)
        return HistGradientBoostingRegressor(**kwargs)

    if family == "xgboost":
        import xgboost as xgb

        from pinneapple_core.runtime_env import check_openmp

        check_openmp("the xgboost family")
        kwargs = dict(n_estimators=400, learning_rate=0.03, max_depth=6, random_state=seed, n_jobs=-1)
        kwargs.update(params)
        return xgb.XGBRegressor(**kwargs)

    if family == "lightgbm":
        import lightgbm as lgb
        kwargs = dict(n_estimators=400, learning_rate=0.03, num_leaves=63, random_state=seed, n_jobs=-1,
                      verbose=-1)
        kwargs.update(params)
        return lgb.LGBMRegressor(**kwargs)

    from catboost import CatBoostRegressor
    kwargs = dict(iterations=400, learning_rate=0.03, depth=6, random_seed=seed, verbose=0)
    kwargs.update(params)
    model = CatBoostRegressor(**kwargs)
    if cats:
        model.set_params(cat_features=cats)
    return model


class TabularEstimator(BaseEstimator):
    """One independently fitted regressor per target, over an encoded, imputed design matrix.

    ``categorical_features`` are column indices in ``X``. They are encoded to integers by their sorted order at
    ``fit`` and are *not* one-hot expanded: the boosting families that take categorical columns natively are better
    at them than an expansion is, and expanding them would multiply the width of an already small table.
    """

    kind = "tabular"
    default_capabilities = EstimatorCapabilities(
        differentiable=False, multi_output=True, uncertainty=False, categorical=True,
        incremental=False, batch_predict=True)

    def __init__(self, family: str = "hist", *, seed: int | None = None,
                 feature_names: Sequence[str] | None = None, target_names: Sequence[str] | None = None,
                 feature_units: dict[str, str] | None = None, target_units: dict[str, str] | None = None,
                 categorical_features: Sequence[int] = (), params: dict[str, Any] | None = None,
                 impute: bool = True, target_transform: str | Sequence[str] = "identity") -> None:
        super().__init__(seed=seed, feature_names=feature_names, target_names=target_names,
                         feature_units=feature_units, target_units=target_units)
        if family not in FAMILIES:
            raise ValueError(f"unknown tabular family '{family}'; known: {', '.join(FAMILIES)}")
        self.family = family
        self.categorical_features = tuple(int(i) for i in categorical_features)
        self.params = dict(params or {})
        self.impute = bool(impute)
        self.target_transform = target_transform
        if isinstance(target_transform, str):
            unknown = {target_transform} - set(_TARGET_TRANSFORMS)
        else:
            unknown = set(target_transform) - set(_TARGET_TRANSFORMS)
        if unknown:
            raise ValueError(f"unknown target transform(s) {sorted(unknown)}; known: "
                             f"{', '.join(sorted(_TARGET_TRANSFORMS))}")
        self._models: list[Any] = []
        self._categories: dict[int, list[float]] = {}
        self._fill: np.ndarray | None = None

    # ── fitting ────────────────────────────────────────────────────────────────────────────────────────
    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        encoded = self._encode(X, fitting=True)
        if self.impute:
            self._fill = _column_fill(encoded)
            encoded = self._apply_fill(encoded)
        self._models = []
        transforms = self._transforms(y.shape[1])
        for j in range(y.shape[1]):
            model = make_backend(self.family, seed=self.seed,
                                 categorical_features=self.categorical_features, params=self.params)
            column = y[:, j]
            usable = np.isfinite(column)
            if usable.sum() < 3:
                raise ValueError(f"target {self.metadata.target_names[j] if self._target_names else j} has "
                                 f"{int(usable.sum())} finite rows: too few to fit")
            if transforms[j] != "identity" and np.any(column[usable] <= 0):
                raise ValueError(
                    f"target '{self._target_names[j] if self._target_names else j}' asks for a '{transforms[j]}' "
                    f"transform and its smallest finite value is {column[usable].min():.4g}: a logarithm needs a "
                    "strictly positive target")
            model.fit(encoded[usable], _FORWARD[transforms[j]](column[usable]))
            self._models.append(model)

    def _predict(self, X: np.ndarray) -> np.ndarray:
        encoded = self._encode(X, fitting=False)
        if self.impute and self._fill is not None:
            encoded = self._apply_fill(encoded)
        transforms = self._transforms(len(self._models))
        return np.column_stack([_INVERSE[transforms[j]](np.asarray(m.predict(encoded), dtype=np.float64).reshape(-1))
                                for j, m in enumerate(self._models)])

    def _transforms(self, n_outputs: int) -> list[str]:
        """One transform per target: a single name applies to all of them, a list names them one by one."""
        if isinstance(self.target_transform, str):
            return [self.target_transform] * n_outputs
        names = list(self.target_transform)
        if len(names) != n_outputs:
            raise ValueError(f"{len(names)} target transforms were declared for {n_outputs} targets")
        return names

    # ── encoding ──────────────────────────────────────────────────────────────────────────────────────
    def _encode(self, X: np.ndarray, *, fitting: bool) -> np.ndarray:
        out = np.asarray(X, dtype=np.float64, order="C").copy()
        for index in self.categorical_features:
            if index >= out.shape[1]:
                raise ValueError(f"categorical feature {index} is out of range for {out.shape[1]} columns")
            if fitting:
                self._categories[index] = sorted(float(v) for v in np.unique(out[np.isfinite(out[:, index]),
                                                                                  index]))
            table = self._categories.get(index, [])
            mapping = {value: position for position, value in enumerate(table)}
            column = out[:, index]
            coded = np.full(column.shape, -1.0)             # -1 is "a category the model has never seen"
            for row, value in enumerate(column):
                if np.isfinite(value):
                    coded[row] = mapping.get(float(value), -1.0)
            out[:, index] = coded
        return out

    def _apply_fill(self, X: np.ndarray) -> np.ndarray:
        out = X.copy()
        holes = ~np.isfinite(out)
        if holes.any():
            out[holes] = np.take(self._fill, np.where(holes)[1])
        return out

    # ── reporting ─────────────────────────────────────────────────────────────────────────────────────
    @property
    def capabilities(self) -> EstimatorCapabilities:
        return EstimatorCapabilities(
            differentiable=False, multi_output=True, uncertainty=False,
            categorical=bool(self.categorical_features), incremental=self.family == "lightgbm",
            batch_predict=True)

    def feature_importance(self) -> dict[str, float] | None:
        """Mean absolute importance across the per-target models, normalised to sum to one.

        ``None`` when the family does not expose one, rather than a made-up ranking.
        """
        if not self._models:
            raise RuntimeError("feature_importance needs a fitted model")
        names = list(self.metadata.feature_names)
        columns: list[np.ndarray] = []
        for model in self._models:
            values = getattr(model, "feature_importances_", None)
            if values is None:
                return None
            columns.append(np.asarray(values, dtype=np.float64).reshape(-1))
        if not columns or columns[0].size != len(names):
            return None
        mean = np.mean(np.vstack(columns), axis=0)
        total = float(mean.sum())
        if total <= 0:
            return None
        return {name: float(value / total) for name, value in zip(names, mean, strict=False)}

    def _notes(self) -> dict[str, Any]:
        return {"family": self.family, "params": self.params,
                "target_transform": (self.target_transform if isinstance(self.target_transform, str)
                                     else list(self.target_transform)),
                "categorical_features": list(self.categorical_features),
                "categorical_levels": {str(k): len(v) for k, v in self._categories.items()},
                "imputed": self.impute, "output_mode": "one_estimator_per_target"}


#: Target transforms. A positive quantity that spans decades -- a pressure drop across a 20:1 range of hydraulic
#: diameters, a thermal resistance, a release rate -- is fitted on its logarithm, which is the same reason
#: ``MLPSurrogate`` in ``pinneapple_design`` has ``log_output``. The transform is recorded in the manifest, so a
#: prediction is always returned in physical units and the caller never has to undo it.
_FORWARD = {"identity": lambda v: v, "log": np.log, "log10": np.log10}
_INVERSE = {"identity": lambda v: v, "log": np.exp, "log10": lambda v: 10.0 ** v}
_TARGET_TRANSFORMS = tuple(_FORWARD)


def _column_fill(X: np.ndarray) -> np.ndarray:
    """Per-column medians of the finite entries (``0`` for a column with none)."""
    fill = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        column = X[:, j]
        finite = column[np.isfinite(column)]
        fill[j] = float(np.median(finite)) if finite.size else 0.0
    return fill
