"""Two surrogates for the same target, differing only in what they are given: parameters or a shape code.

The question is deliberately narrow. Not "which model is best" -- that would need model selection, a budget
and a leaderboard -- but: **does replacing a body's six design parameters with a six-number shape code cost
anything in the drag it predicts?** Everything that could make the answer about something else is therefore
held fixed:

* the same target (``Cd``) and the same samples (the 76 usable ``car_lbm`` runs);
* the same estimator, :func:`fit_ridge` -- ridge regression on z-scored inputs with one fixed
  ``alpha`` -- with the same seed discipline (there is no randomness in the fit at all);
* the same folds: ``n_splits``-fold, ``n_repeats``-repeated, stratified by nothing but shuffled with a fixed
  seed, so both representations see exactly the same held-out shapes;
* the shape code is refitted **inside each fold** on that fold's training shapes only, so a held-out shape's
  code never comes from a basis that saw it.

The reported errors are therefore per-representation, on identical data, with the paired difference carrying
the uncertainty: each held-out shape has one out-of-fold prediction per repeat, and
:func:`bootstrap_mean_ci` resamples the shapes to put an interval on the difference of the two mean absolute
errors.

    from pinneapple_design.geometry.shape_code import run_surrogate_comparison
    report = run_surrogate_comparison()
    report["summary"]["mae_difference"]        # shape code minus parametric, in Cd

A caveat the numbers cannot fix: the shape code is a *function* of the design parameters, so it cannot carry
more information than they do. The interesting outcome is therefore equality; a shape code that beat the
parameters on 76 shapes would be evidence of an unstable estimate, not of a better representation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .encoder import ShapeCodeEncoder
from .families import car_lbm_dataset, car_silhouettes

__all__ = [
    "fit_ridge",
    "zscore_fit",
    "folds",
    "SurrogateOutcome",
    "run_surrogate_comparison",
    "bootstrap_mean_ci",
    "regression_scores",
]


# ---------------------------------------------------------------------------
# The estimator: one ridge regression, no randomness, no per-representation tuning
# ---------------------------------------------------------------------------

def zscore_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Training mean and standard deviation per column; a constant column gets a unit scale.

    Returned rather than applied so the caller can use the *training* statistics on the held-out rows: a
    scaler fitted on both sides would leak the test set into the features.
    """
    a = np.asarray(X, dtype=np.float64)
    mu = a.mean(axis=0)
    sd = a.std(axis=0, ddof=1) if len(a) > 1 else np.ones_like(mu)
    sd = np.where(sd > 0, sd, 1.0)
    return mu, sd


def fit_ridge(X: np.ndarray, y: np.ndarray, *, alpha: float = 1e-2) -> dict:
    """Ridge regression with an intercept, solved in closed form on z-scored columns.

    ``alpha`` is a single fixed number applied identically to both representations: the comparison is about
    the input representation, so letting each representation choose its own penalty (or its own model) would
    make the difference partly a difference of tuning. ``alpha`` is scaled by the number of training rows so
    that its strength does not change when the fold size does.

    Parameters
    ----------
    X : np.ndarray
        ``(n, p)`` inputs.
    y : np.ndarray
        ``(n,)`` targets.
    alpha : float, optional
        Penalty on the standardised coefficients, per row of the design matrix. Default ``1e-2``.

    Returns
    -------
    dict
        ``mean``, ``scale`` (the training statistics), ``coef`` (on the standardised scale) and ``intercept``
        -- enough to call :func:`predict_ridge` on new rows.

    Raises
    ------
    ValueError
        If fewer than two rows are given, or if the shapes of ``X`` and ``y`` disagree.
    """
    A = np.asarray(X, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64).ravel()
    if A.ndim != 2:
        raise ValueError(f"X must be (n, p), got shape {A.shape}")
    if len(A) != len(b):
        raise ValueError(f"X has {len(A)} rows but y has {len(b)}")
    if len(A) < 2:
        raise ValueError("ridge regression needs at least 2 rows")
    mu, sd = zscore_fit(A)
    Z = (A - mu) / sd
    y0 = float(b.mean())
    gram = Z.T @ Z + float(alpha) * len(A) * np.eye(Z.shape[1])
    coef = np.linalg.solve(gram, Z.T @ (b - y0))
    return {"mean": mu, "scale": sd, "coef": coef, "intercept": y0, "alpha": float(alpha),
            "n_train": int(len(A)), "n_features": int(Z.shape[1])}


def predict_ridge(model: dict, X: np.ndarray) -> np.ndarray:
    """Prediction of a model returned by :func:`fit_ridge`."""
    A = np.asarray(X, dtype=np.float64)
    Z = (A - model["mean"]) / model["scale"]
    return Z @ model["coef"] + model["intercept"]


def regression_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Mean absolute error, root mean squared error and R² of a prediction, against ``y_true``.

    R² is the conventional ``1 - SSE / SST`` around the *measured* mean, so a negative value means the
    surrogate is worse than predicting the mean drag of the family.
    """
    t = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(y_pred, dtype=np.float64).ravel()
    err = p - t
    sst = float(np.sum((t - t.mean()) ** 2))
    return {
        "n": int(len(t)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": float(1.0 - np.sum(err ** 2) / sst) if sst > 0 else float("nan"),
    }


# ---------------------------------------------------------------------------
# The split
# ---------------------------------------------------------------------------

def folds(n: int, *, n_splits: int = 5, n_repeats: int = 5, seed: int = 0) -> list[np.ndarray]:
    """Held-out index arrays of a repeated k-fold split, in a fixed order.

    The rows are shuffled by a ``numpy.random.default_rng(seed)`` permutation per repeat and cut into
    ``n_splits`` contiguous blocks, so repeat ``r`` and repeat ``r+1`` hold out different shapes and the fold
    sizes differ by at most one. Both representations are evaluated on the very same arrays.

    Parameters
    ----------
    n : int
        Number of samples.
    n_splits : int, optional
        Folds per repeat; default 5.
    n_repeats : int, optional
        Independent shuffles; default 5, so with 76 shapes each is held out about five times.
    seed : int, optional
        Seed of the permutation.

    Returns
    -------
    list of np.ndarray
        ``n_splits * n_repeats`` arrays of test indices.

    Raises
    ------
    ValueError
        If ``n_splits`` is smaller than 2 or larger than ``n``.
    """
    if n_splits < 2:
        raise ValueError(f"a split needs at least 2 folds, got {n_splits}")
    if n_splits > n:
        raise ValueError(f"cannot make {n_splits} folds from {n} samples")
    rng = np.random.default_rng(int(seed))
    out = []
    for _ in range(int(n_repeats)):
        idx = rng.permutation(n)
        for k in range(int(n_splits)):
            out.append(idx[k::int(n_splits)])
    return out


# ---------------------------------------------------------------------------
# The comparison
# ---------------------------------------------------------------------------

@dataclass
class SurrogateOutcome:
    """One representation's out-of-fold predictions, and what they cost.

    Attributes
    ----------
    name : str
        ``"parametric"`` or ``"shape_code"``.
    n_features : int
        Width of the input this representation offers.
    predictions : np.ndarray
        ``(n_repeats, n)`` out-of-fold prediction of every sample, one row per repeat.
    scores : list of dict
        Per-fold :func:`regression_scores`, in :func:`folds` order.
    code_energy : list of float
        Per-fold fraction of the training variance the shape code captured (empty for the parametric input).
    """

    name: str
    n_features: int
    predictions: np.ndarray
    scores: list[dict]
    code_energy: list[float]

    def mean_scores(self) -> dict:
        """Mean and spread over the folds of MAE, RMSE and R² -- the fold-to-fold spread is part of the answer."""
        out = {}
        for key in ("mae", "rmse", "r2"):
            vals = np.array([s[key] for s in self.scores], dtype=np.float64)
            out[key] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                        "min": float(vals.min()), "max": float(vals.max())}
        out["n_folds"] = len(self.scores)
        return out

    def pooled_scores(self, y: np.ndarray) -> dict:
        """Scores of the repeat-averaged out-of-fold prediction over all samples (the pooled view)."""
        return regression_scores(y, self.predictions.mean(axis=0))


def bootstrap_mean_ci(values: np.ndarray, *, n_boot: int = 2000, level: float = 0.95,
                      seed: int = 0) -> dict:
    """Percentile bootstrap interval of the mean of ``values``.

    Parameters
    ----------
    values : np.ndarray
        Sample of numbers (per-shape errors, paired differences, AUCs...).
    n_boot : int, optional
        Bootstrap resamples; default 2000.
    level : float, optional
        Two-sided coverage; default 0.95.
    seed : int, optional
        Seed of the resampling generator, so the interval is reproducible.

    Returns
    -------
    dict
        ``mean``, ``lo``, ``hi`` and ``n``. With fewer than two values the interval collapses onto the value
        and that is reported rather than hidden.
    """
    a = np.asarray(values, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        raise ValueError("no finite values to bootstrap")
    if a.size < 2:
        return {"mean": float(a.mean()), "lo": float(a.mean()), "hi": float(a.mean()), "n": int(a.size)}
    rng = np.random.default_rng(int(seed))
    draws = rng.integers(0, a.size, size=(int(n_boot), a.size))
    means = a[draws].mean(axis=1)
    tail = (1.0 - float(level)) / 2.0
    return {"mean": float(a.mean()), "lo": float(np.quantile(means, tail)),
            "hi": float(np.quantile(means, 1.0 - tail)), "n": int(a.size)}


def run_surrogate_comparison(designs=None, cd=None, silhouettes=None, *, n_components: int = 6,
                             n_splits: int = 5, n_repeats: int = 5, seed: int = 0,
                             alpha: float = 1e-2) -> dict:
    """Train both surrogates on identical folds and report their errors and their paired difference.

    Parameters
    ----------
    designs : np.ndarray, optional
        ``(n, 6)`` design parameters; read from the ``car_lbm`` runs when omitted.
    cd : np.ndarray, optional
        ``(n,)`` measured drag; read from the runs when omitted.
    silhouettes : np.ndarray, optional
        ``(n, ny, nx)`` signed-distance fields of the same shapes; built from ``designs`` when omitted.
    n_components : int, optional
        Length of the shape code, default 6 -- the width of the parametric input.
    n_splits, n_repeats, seed : int, optional
        The split, see :func:`folds`.
    alpha : float, optional
        Ridge penalty, see :func:`fit_ridge`.

    Returns
    -------
    dict
        ``parametric`` and ``shape_code`` (:class:`SurrogateOutcome` as dicts), the split, and ``summary`` with
        the pooled scores, the per-shape errors, the paired difference and its bootstrap interval.
    """
    data = None
    if designs is None or cd is None:
        data = car_lbm_dataset()
    X = np.asarray(designs if designs is not None else data.design_matrix(), dtype=np.float64)
    y = np.asarray(cd if cd is not None else data.cd, dtype=np.float64).ravel()
    if X.ndim != 2 or len(X) != len(y):
        raise ValueError(f"designs {X.shape} and cd {np.shape(y)} disagree")
    S = np.asarray(silhouettes) if silhouettes is not None else car_silhouettes(X)
    if len(S) != len(X):
        raise ValueError(f"{len(S)} silhouettes for {len(X)} designs")
    n = len(X)

    n_repeats = int(n_repeats)
    test_folds = folds(n, n_splits=n_splits, n_repeats=n_repeats, seed=seed)
    pred_param = np.zeros((n_repeats, n))
    pred_code = np.zeros((n_repeats, n))
    scores_param: list[dict] = []
    scores_code: list[dict] = []
    energy: list[float] = []
    decoder_dims: list[int] = []

    for f, test in enumerate(test_folds):
        rep = f // int(n_splits)
        train = np.setdiff1d(np.arange(n), test)
        model_p = fit_ridge(X[train], y[train], alpha=alpha)

        # the shape code is fitted on this fold's training shapes only, so a held-out shape's code never
        # comes from a basis that has seen it
        enc = ShapeCodeEncoder(n_components=n_components).fit(S[train])
        codes = enc.encode_batch(S)
        model_c = fit_ridge(codes[train], y[train], alpha=alpha)

        pred_param[rep, test] = predict_ridge(model_p, X[test])
        pred_code[rep, test] = predict_ridge(model_c, codes[test])
        scores_param.append(regression_scores(y[test], pred_param[rep, test]))
        scores_code.append(regression_scores(y[test], pred_code[rep, test]))
        energy.append(enc.energy_captured)
        decoder_dims.append(enc.dim)

    param = SurrogateOutcome("parametric", X.shape[1], pred_param, scores_param, [])
    code = SurrogateOutcome("shape_code", int(decoder_dims[0]), pred_code, scores_code, energy)

    err_param = np.abs(pred_param.mean(axis=0) - y)
    err_code = np.abs(pred_code.mean(axis=0) - y)
    diff = err_code - err_param
    summary = {
        "n_samples": n,
        "split": {"n_splits": int(n_splits), "n_repeats": n_repeats, "seed": int(seed),
                  "held_out_per_fold": sorted({int(len(t)) for t in test_folds}),
                  "times_held_out_per_sample": int(len(test_folds) // n_repeats)},
        "alpha": float(alpha),
        "n_components": int(n_components),
        "code_energy_mean": float(np.mean(energy)),
        "parametric": {"folds": param.mean_scores(), "pooled": param.pooled_scores(y),
                       "mae_per_shape": err_param.tolist()},
        "shape_code": {"folds": code.mean_scores(), "pooled": code.pooled_scores(y),
                       "mae_per_shape": err_code.tolist()},
        "mae_difference": {
            "mean": float(diff.mean()),
            "relative_to_parametric": float(diff.mean() / err_param.mean()),
            "ci95": bootstrap_mean_ci(diff, seed=seed),
            "per_shape": diff.tolist(),
            "shape_code_no_worse": bool(diff.mean() <= 0.0),
            "shape_code_no_worse_within_ci": bool(bootstrap_mean_ci(diff, seed=seed)["hi"] <= 0.0),
        },
        "mae_ratio": float(err_code.mean() / err_param.mean()),
        "target": {"cd_mean": float(y.mean()), "cd_std": float(y.std(ddof=1)),
                   "cd_min": float(y.min()), "cd_max": float(y.max())},
    }
    return {
        "parametric": {"name": param.name, "n_features": param.n_features,
                       "folds": scores_param},
        "shape_code": {"name": code.name, "n_features": code.n_features,
                       "folds": scores_code, "code_energy": energy, "decoder_dims": decoder_dims},
        "summary": summary,
    }
