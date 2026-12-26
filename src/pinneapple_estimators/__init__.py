"""PINNeAPPle estimators: one contract for every model that is not a field surrogate (#1950-#1953).

The library's neural half trains on fields, with autograd, a physics residual and a trainer. A thermal table of 200
rows wants a gradient booster, and a response surface wants ridge regression, and forcing either of those through the
neural trainer is how a library ends up with three half-shared preprocessing pipelines. This package is the other
half of the same contract:

==========================  ====================================================================================
:mod:`.protocol`            ``Estimator`` (fit / predict / save / load), ``EstimatorCapabilities`` (can it be
                            differentiated? does it take several targets? does it carry an uncertainty?),
                            ``EstimatorMetadata`` (names, units, seed, version) and ``EstimatorRegistry``.
                            ``check_estimator`` is the compatibility suite a new adapter has to pass.
:mod:`.base`                ``BaseEstimator``: the shared fitted flag, shape rules and save/load round trip.
:mod:`.adapters.sklearn_adapter`
                            any scikit-learn regressor, one copy per target when it is single-output.
:mod:`.adapters.torch_adapter`
                            an ``nn.Module`` behind the contract, with ``fit_fn``/``predict_fn`` supplied by the
                            caller so no training loop is imposed, and ``predict_tensor`` as the differentiable door.
:mod:`.tabular`             ``TabularEstimator``: multi-output, categorical-aware, reproducible, over
                            scikit-learn's histogram boosting or XGBoost/LightGBM/CatBoost when installed.
:mod:`.features`            ``FeaturePipeline`` (declared units, transforms, provenance) and ``nondimensional``
                            (Re, Pr, Nu, Bi, Pe, Gr, Ra, Ma, dimensionally checked), plus ``leakage_check``.

    import pinneapple as pp
    est = pp.estimators.TabularEstimator("hist", target_names=("nu_avg",),
                                         target_units={"nu_avg": "1"}).fit(X, y)
    print(pp.estimators.describe(est))

Correspondence with the neural half: a ``TorchEstimator`` is differentiable and can go inside a design loop, a
``TabularEstimator`` is not and must not be put there. That is a declared capability, not a runtime discovery.

What this package does **not** do: it does not decide whether a model may be used. ``pinneapple_veriphysics.tabular_gates``
asks the physical questions (bounds, conservation, domain of validity, held-out error) and
``pinneapple_data.review`` records the engineer's answer. A fitted estimator is a candidate until those two speak.
"""
from __future__ import annotations

from .adapters.sklearn_adapter import SklearnEstimator
from .adapters.torch_adapter import TorchEstimator
from .base import BaseEstimator
from .features import (
    GROUPS,
    ColumnSpec,
    DimensionalError,
    FeaturePipeline,
    GroupDefinition,
    LeakageFinding,
    dimension_of,
    leakage_check,
    nondimensional,
)
from .protocol import (
    PROTOCOL_VERSION,
    Estimator,
    EstimatorCapabilities,
    EstimatorCompatibilityError,
    EstimatorMetadata,
    EstimatorRegistry,
    check_estimator,
    describe,
    load,
    save,
)
from .tabular import FAMILIES, TabularEstimator, available_families, make_backend

__all__ = [
    "Estimator", "EstimatorCapabilities", "EstimatorMetadata", "EstimatorRegistry", "EstimatorCompatibilityError",
    "PROTOCOL_VERSION", "check_estimator", "describe", "save", "load",
    "BaseEstimator", "SklearnEstimator", "TorchEstimator",
    "TabularEstimator", "FAMILIES", "available_families", "make_backend",
    "FeaturePipeline", "ColumnSpec", "nondimensional", "GROUPS", "GroupDefinition", "DimensionalError",
    "leakage_check", "LeakageFinding", "dimension_of",
]


def _register_defaults() -> None:
    """The families this machine can build, registered once at import."""
    registry = EstimatorRegistry
    if registry.names():
        return
    registry.register("sklearn", SklearnEstimator, requires=["sklearn"],
                      capabilities=EstimatorCapabilities(multi_output=True, incremental=True),
                      summary="any scikit-learn regressor behind the contract", takes_arguments=True)
    registry.register("torch", TorchEstimator, requires=["torch"],
                      capabilities=EstimatorCapabilities(differentiable=True, multi_output=True),
                      summary="an nn.Module with caller-supplied fit_fn/predict_fn", takes_arguments=True)
    registry.register("ridge", lambda **kw: SklearnEstimator(_ridge(), **kw), requires=["sklearn"],
                      capabilities=EstimatorCapabilities(multi_output=True),
                      summary="standardised ridge regression: the classical baseline")
    registry.register("random_forest", lambda **kw: SklearnEstimator(_forest(), **kw), requires=["sklearn"],
                      capabilities=EstimatorCapabilities(multi_output=True),
                      summary="random forest, one estimator per target")
    registry.register("gaussian_process", lambda **kw: SklearnEstimator(_gp(), **kw), requires=["sklearn"],
                      capabilities=EstimatorCapabilities(multi_output=True, uncertainty=True),
                      summary="Gaussian process with a predictive standard deviation")
    registry.register("svr", lambda **kw: SklearnEstimator(_svr(), **kw), requires=["sklearn"],
                      capabilities=EstimatorCapabilities(multi_output=True),
                      summary="support-vector regression, one estimator per target; no predictive uncertainty")
    for family in ("hist", "xgboost", "lightgbm", "catboost"):
        registry.register(family, lambda family=family, **kw: TabularEstimator(family, **kw),
                          requires=[pkg] if (pkg := FAMILIES[family]) else [],
                          capabilities=EstimatorCapabilities(multi_output=True, categorical=True),
                          summary=f"{family} gradient boosting over an encoded design matrix")


def _ridge():
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))


def _forest():
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(n_estimators=300, n_jobs=-1)


def _gp():
    from sklearn.gaussian_process import GaussianProcessRegressor
    return GaussianProcessRegressor(normalize_y=True)


def _svr():
    from sklearn.svm import SVR
    return SVR()

_register_defaults()
