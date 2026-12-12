"""Geometry out-of-distribution from a **latent shape density**, next to the shape-descriptor guardrail.

:class:`pinneapple_analysis.verification.geometry_ood_guardrail.GeometryOODGuardrail` decides whether an input
body is the kind of shape a model was built for by extracting 13 descriptors from a mesh (centroid, bounding
box, PCA eigenvalues, surface area, aspect ratio, a curvature proxy) and testing a **diagonal** Mahalanobis
distance against a reference set, reporting a p-value. This module asks the same question from the other side
of the same coin: flatten the body's signed-distance field, keep a low-dimensional shape code
(:class:`pinneapple_design.geometry.shape_code.ShapeCodeEncoder`), and test the code's Mahalanobis distance
under a **full** covariance fitted on the reference codes -- the density of shape, rather than 13 summaries of
it.

The two are meant to be used interchangeably by a caller: same constructor arguments (``warn_p``, ``reject_p``),
same ``fit``/``query`` rhythm, same convention for the returned ``score`` (a p-value in ``[0, 1]`` where 1.0 is
perfectly typical and values near 0 are anomalous), same ``"OK"``/``"WARN"``/``"REJECT"`` classification. What
differs is what they see, and that difference is what
:func:`compare_ood_scores` measures: the same reference shapes, the same held-out shapes, the same
out-of-family set, both scored, and the two AUCs put side by side with their uncertainty.

    from pinneapple_design.geometry.shape_code import DEFAULT_GRID
    from pinneapple_analysis.verification.latent_geometry_ood import LatentGeometryOODGuardrail
    guard = LatentGeometryOODGuardrail().fit(reference_sdfs)      # (n, ny, nx)
    result = guard.query(new_sdf)
    result.score, result.status                                    # p-value, "OK"/"WARN"/"REJECT"

Why a full covariance here and a diagonal one there
---------------------------------------------------
The guardrail's own docstring explains its diagonal choice: 13 descriptors, most of them nearly constant
across a primitive-based reference catalog, make a full covariance data-starved. A six-number shape code fitted
on ~60 reference shapes is the opposite situation -- six parameters against 60 samples is well conditioned, and
the modes of a POD basis are *orthogonal over the reference set* but their coefficients are not independent
(the shapes a parametric family actually visits are correlated), so the off-diagonal terms are exactly the
information a diagonal model throws away. The covariance is still not allowed to be singular: a small jitter
relative to its own trace is added, and the number of reference shapes is reported on every result.

Both scorers are still subject to the same honesty limit, stated here rather than buried: **a density can only
tell you a shape is far from what it was fitted on, not that it is wrong**, and with a few dozen reference
shapes the tail of the density is extrapolation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2, gaussian_kde

from pinneapple_analysis.verification.geometry_ood_guardrail import GeometryOODGuardrail
from pinneapple_analysis.verification.ood_metrics import ranking_metrics
from pinneapple_design.geometry.shape_code.encoder import ShapeCodeEncoder
from pinneapple_design.geometry.shape_code.silhouette import (
    DEFAULT_GRID,
    SilhouetteGrid,
    prism_mesh,
)

__all__ = [
    "LatentOODResult",
    "LatentGeometryOODGuardrail",
    "outline_views",
    "auroc_with_ci",
    "compare_ood_scores",
    "latent_ood_auc_by_code_length",
]


# ---------------------------------------------------------------------------
# Result type -- the guardrail's own result, plus the code it was built from
# ---------------------------------------------------------------------------

@dataclass
class LatentOODResult:
    """Output of one :meth:`LatentGeometryOODGuardrail.query` call.

    Attributes mirror :class:`pinneapple_analysis.verification.geometry_ood_guardrail.GeometryOODResult` where
    the two quantities are the same thing, so a caller can read either result without a mapping table.

    Attributes
    ----------
    score : float
        p-value in ``[0, 1]``, 1.0 = indistinguishable from the reference shapes, near 0 = far out of
        distribution. For ``density="mahalanobis"`` it is ``chi2.sf(mahalanobis_sq, df=dof)``; for
        ``density="kde"`` it is the fraction of reference codes whose density is at or below the query's (a
        permutation p-value, so 1.0 means "as typical as the most typical reference shape" and the smallest
        attainable value is ``1 / n_reference``), so both densities answer with the same kind of number.
    mahalanobis_sq : float
        The full-covariance Mahalanobis distance of the code, ``(z - m)^T C^-1 (z - m)``, computed for both
        densities so the two can be compared on one scale.
    dof : int
        Length of the code -- the degrees of freedom of the p-value under the Gaussian reference.
    status : str
        ``"OK"``, ``"WARN"`` or ``"REJECT"``, by the same thresholds as the shape-descriptor guardrail.
    n_reference : int
        How many reference shapes the density was fitted on.
    latent_code : np.ndarray
        The query's own code, so the verdict can be traced to the numbers behind it.
    density : str
        ``"mahalanobis"`` or ``"kde"``.
    source_summary : str
        One line quoting the numbers behind :attr:`score`.
    """

    score: float
    mahalanobis_sq: float
    dof: int
    status: str
    n_reference: int
    latent_code: np.ndarray
    density: str = "mahalanobis"
    source_summary: str = ""


# ---------------------------------------------------------------------------
# The guardrail
# ---------------------------------------------------------------------------

class LatentGeometryOODGuardrail:
    """A density on shape codes, and a p-value-like score for a new body.

    Parameters
    ----------
    encoder : ShapeCodeEncoder, optional
        The encoder whose codes the density is fitted on. When omitted, a
        :class:`~pinneapple_design.geometry.shape_code.ShapeCodeEncoder` with ``n_components`` modes is built
        -- and it is refitted by every :meth:`fit`, which is what makes a fold-by-fold evaluation possible
        without leaking the held-out shapes into the basis.
    n_components : int, optional
        Length of the code used when ``encoder`` is ``None``; default 6.
    warn_p, reject_p : float, optional
        Same meaning and same defaults (0.05, 0.01) as
        :class:`~pinneapple_analysis.verification.geometry_ood_guardrail.GeometryOODGuardrail`, so the two
        flags line up.
    density : str, optional
        ``"mahalanobis"`` (default) or ``"kde"``.

    Raises
    ------
    ValueError
        If the thresholds are out of order or ``density`` is not one of the two implemented.
    """

    def __init__(self, encoder: ShapeCodeEncoder | None = None, *, n_components: int = 6,
                 warn_p: float = 0.05, reject_p: float = 0.01, density: str = "mahalanobis"):
        if not 0.0 <= reject_p <= warn_p <= 1.0:
            raise ValueError(f"require 0 <= reject_p ({reject_p}) <= warn_p ({warn_p}) <= 1")
        if density not in ("mahalanobis", "kde"):
            raise ValueError(f"density must be 'mahalanobis' or 'kde', got {density!r}")
        self.encoder = encoder if encoder is not None else ShapeCodeEncoder(n_components=int(n_components))
        self.warn_p = float(warn_p)
        self.reject_p = float(reject_p)
        self.density = density
        self.mean_: np.ndarray | None = None
        self.cov_inv_: np.ndarray | None = None
        self._kde = None
        self._reference_densities: np.ndarray | None = None
        self.n_reference = 0
        self.reference_codes_: np.ndarray | None = None

    # -- fitting -----------------------------------------------------------

    def fit(self, shapes: np.ndarray) -> LatentGeometryOODGuardrail:
        """Fit the encoder and the density on reference shapes, ``(n, ny, nx)`` signed-distance fields.

        Raises
        ------
        ValueError
            If fewer than three shapes are given: two shapes define a mean and a covariance of rank one, which
            would make every later query look either perfectly typical or infinitely anomalous.
        """
        a = np.asarray(shapes, dtype=np.float64)
        if a.ndim != 3:
            raise ValueError(f"expected (n, ny, nx) signed-distance fields, got shape {a.shape}")
        if len(a) < 3:
            raise ValueError(f"LatentGeometryOODGuardrail.fit() needs at least 3 reference shapes, got {len(a)}")
        self.encoder.fit(a)
        codes = self.encoder.encode_batch(a)
        self.reference_codes_ = codes
        self.n_reference = int(len(codes))
        self.mean_ = codes.mean(axis=0)
        d = codes.shape[1]
        cov = np.cov(codes, rowvar=False, ddof=1)
        cov = np.atleast_2d(cov)
        # a jitter relative to the covariance's own scale, so a near-degenerate direction does not become a
        # perfect oracle that sends every query to a p-value of 0
        trace = float(np.trace(cov))
        jitter = 1e-10 * (trace / d if trace > 0 else 1.0)
        self.cov_inv_ = np.linalg.inv(cov + jitter * np.eye(d))
        if self.density == "kde":
            self._kde = gaussian_kde(codes.T)
            self._reference_densities = self._kde(codes.T)
        return self

    def _check_fitted(self) -> None:
        if self.mean_ is None or self.cov_inv_ is None:
            raise RuntimeError("LatentGeometryOODGuardrail used before fit().")

    # -- scoring -----------------------------------------------------------

    def _mahalanobis(self, codes: np.ndarray) -> np.ndarray:
        z = codes - self.mean_
        return np.einsum("ij,jk,ik->i", z, self.cov_inv_, z)

    def score_batch(self, shapes: np.ndarray) -> np.ndarray:
        """p-value of each shape, ``(n,)`` -- 1.0 typical, near 0 anomalous."""
        self._check_fitted()
        codes = self.encoder.encode_batch(np.asarray(shapes, dtype=np.float64))
        maha = self._mahalanobis(codes)
        if self.density == "mahalanobis":
            return chi2.sf(maha, df=codes.shape[1])
        dens = self._kde(codes.T)
        # the same direction as the Gaussian p-value: a typical shape gets a *large* score, an anomalous one
        # a small score, so a caller can swap the two densities without flipping the sign of anything
        return np.array([float(np.mean(self._reference_densities <= d)) for d in dens])

    def query(self, shape: np.ndarray) -> LatentOODResult:
        """Score one shape, ``(ny, nx)``."""
        self._check_fitted()
        a = np.asarray(shape, dtype=np.float64)
        if a.ndim != 2:
            raise ValueError(f"expected one (ny, nx) field, got shape {a.shape}")
        code = self.encoder.encode(a)
        maha = float(self._mahalanobis(code[None, :])[0])
        score = float(self.score_batch(a[None, :])[0])
        status = self._classify(score)
        summary = (
            f"status={status}, density={self.density}, mahalanobis_sq={maha:.4g} "
            f"(dof={self.encoder.dim}), p_value={score:.4g}, n_reference={self.n_reference}"
        )
        return LatentOODResult(score=score, mahalanobis_sq=maha, dof=self.encoder.dim, status=status,
                               n_reference=self.n_reference, latent_code=code, density=self.density,
                               source_summary=summary)

    def _classify(self, p_value: float) -> str:
        if p_value < self.reject_p:
            return "REJECT"
        if p_value < self.warn_p:
            return "WARN"
        return "OK"


# ---------------------------------------------------------------------------
# One body, two views: the raster the latent score reads and the mesh the guardrail reads
# ---------------------------------------------------------------------------

def outline_views(outlines, *, grid: SilhouetteGrid = DEFAULT_GRID,
                  thickness: float = 0.1) -> dict:
    """The same bodies seen twice: signed-distance fields for the latent score, prisms for the guardrail.

    The guardrail takes a ``MeshData``; the latent score takes a fixed-lattice field. Both are built from the
    *same* polygon here, so a difference between the two AUCs later is a difference of representation and not
    of the body that was fed in.

    Parameters
    ----------
    outlines : sequence of np.ndarray
        Closed ``(n, 2)`` polygons, in car lengths.
    grid : SilhouetteGrid, optional
        The lattice the fields are rasterised on.
    thickness : float, optional
        Depth of the extruded prism, in car lengths. Identical for every body of both families, so it cannot
        by itself separate them.

    Returns
    -------
    dict
        ``{"sdf": (n, ny, nx) array, "meshes": list of MeshData}``.
    """
    outlines = list(outlines)
    return {
        "sdf": np.stack([grid.sdf(o) for o in outlines]),
        "meshes": [prism_mesh(o, float(thickness)) for o in outlines],
    }


# ---------------------------------------------------------------------------
# AUC, with the uncertainty of a finite set of shapes
# ---------------------------------------------------------------------------

def auroc_with_ci(anomaly_in: np.ndarray, anomaly_ood: np.ndarray, *, n_boot: int = 2000,
                  seed: int = 0, level: float = 0.95) -> dict:
    """AUC of an anomaly score separating two sets, with a percentile bootstrap over the shapes.

    Parameters
    ----------
    anomaly_in : np.ndarray
        Anomaly scores (higher = more anomalous) of the in-distribution bodies.
    anomaly_ood : np.ndarray
        Anomaly scores of the out-of-distribution bodies.
    n_boot : int, optional
        Bootstrap resamples; the two classes are resampled independently, which is the right null because
        nothing pairs an in-distribution body with an out-of-distribution one.
    seed : int, optional
        Seed of the resampling generator.
    level : float, optional
        Two-sided coverage; default 0.95.

    Returns
    -------
    dict
        ``auc``, ``ci`` (``[lo, hi]``), ``n_in``, ``n_ood``, ``separated`` (whether the interval excludes
        chance, i.e. its lower end is above 0.5).
    """
    a = np.asarray(anomaly_in, dtype=np.float64).ravel()
    b = np.asarray(anomaly_ood, dtype=np.float64).ravel()
    if a.size < 2 or b.size < 2:
        raise ValueError(f"two classes with at least 2 members each are needed, got {a.size} and {b.size}")

    def auc(x: np.ndarray, y: np.ndarray) -> float:
        labels = np.r_[np.zeros(len(x)), np.ones(len(y))]
        scores = np.r_[x, y]
        return float(ranking_metrics(labels, scores)["auroc"])

    point = auc(a, b)
    rng = np.random.default_rng(int(seed))
    tail = (1.0 - float(level)) / 2.0
    draws = []
    for _ in range(int(n_boot)):
        draws.append(auc(a[rng.integers(0, len(a), len(a))], b[rng.integers(0, len(b), len(b))]))
    lo, hi = float(np.quantile(draws, tail)), float(np.quantile(draws, 1.0 - tail))
    return {"auc": point, "ci": [lo, hi], "n_in": int(a.size), "n_ood": int(b.size),
            "separated": bool(lo > 0.5)}


def latent_ood_auc_by_code_length(in_distribution: list, out_of_distribution: list, *,
                                  test_folds: list[np.ndarray], lengths=(2, 4, 6, 8, 10, 12, 16),
                                  grid: SilhouetteGrid = DEFAULT_GRID, seed: int = 0,
                                  n_boot: int = 2000) -> dict:
    """Pooled AUC of the latent density against a foreign family, for several code lengths.

    The headline code length is the one that matches the design parameters (6), because that is the fair
    comparison; this sweep says whether the tail of the density is limited by the code length or by the
    information a code of that length can hold at all. It is a sensitivity, reported whole, not a search for
    the length that passes.

    Parameters
    ----------
    in_distribution, out_of_distribution : sequence of np.ndarray
        Closed polygons of the two families (both views are built from the same polygons).
    test_folds : list of np.ndarray
        Held-out indices per fold, as in :func:`compare_ood_scores`.
    lengths : sequence of int
        Code lengths to score.
    grid : SilhouetteGrid, optional
        Lattice for the fields.
    seed, n_boot : int, optional
        Bootstrapping of each AUC's interval.

    Returns
    -------
    dict
        One entry per length: the pooled AUC with its interval and the per-fold mean.
    """
    view_in = np.stack([grid.sdf(o) for o in in_distribution])
    view_ood = np.stack([grid.sdf(o) for o in out_of_distribution])
    n, n_ood = len(view_in), len(view_ood)
    out: dict[str, dict] = {}
    for k in lengths:
        p_in = np.full((len(test_folds), n), np.nan)
        p_ood = np.zeros((len(test_folds), n_ood))
        for f, test in enumerate(test_folds):
            test = np.asarray(test, dtype=int)
            train = np.setdiff1d(np.arange(n), test)
            guard = LatentGeometryOODGuardrail(ShapeCodeEncoder(n_components=int(k))).fit(view_in[train])
            p_in[f, test] = guard.score_batch(view_in[test])
            p_ood[f] = guard.score_batch(view_ood)
        pooled = auroc_with_ci(1.0 - np.nanmean(p_in, axis=0), 1.0 - p_ood.mean(axis=0),
                               n_boot=n_boot, seed=seed)
        per_fold = [float(auroc_with_ci(1.0 - p_in[f, np.asarray(t, int)], 1.0 - p_ood[f],
                                       n_boot=max(50, int(n_boot) // 10), seed=seed + f)["auc"])
                    for f, t in enumerate(test_folds)]
        out[str(int(k))] = {"pooled": pooled, "per_fold_mean": float(np.mean(per_fold)),
                            "per_fold_std": float(np.std(per_fold, ddof=1)) if len(per_fold) > 1 else 0.0}
    return out


def _p_value_scale(p_in: np.ndarray, p_ood: np.ndarray) -> dict:
    """Where the p-values of the two sets actually sit, so a saturated comparison is visible as such.

    A p-value that underflows to exactly 0 has stopped ranking: every body far enough away is tied at zero,
    and an AUC built on it is decided only by the in-distribution side. Reporting the counts is how a reader
    can tell a score that separated the sets from a score that ran out of floating point.
    """
    a = np.asarray(p_in, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    b = np.asarray(p_ood, dtype=np.float64).ravel()
    return {
        "in_distribution": {"min": float(a.min()), "median": float(np.median(a)),
                            "max": float(a.max()), "exactly_zero": int(np.sum(a == 0.0))},
        "out_of_distribution": {"min": float(b.min()), "median": float(np.median(b)),
                                "max": float(b.max()), "exactly_zero": int(np.sum(b == 0.0)),
                                "n": int(b.size)},
    }


def _bootstrap_mean_ci(values, *, n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> dict:
    a = np.asarray(values, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    if a.size < 2:
        return {"mean": float(a.mean()) if a.size else float("nan"), "lo": float("nan"), "hi": float("nan"),
                "n": int(a.size)}
    rng = np.random.default_rng(int(seed))
    means = a[rng.integers(0, a.size, size=(int(n_boot), a.size))].mean(axis=1)
    tail = (1.0 - float(level)) / 2.0
    return {"mean": float(a.mean()), "lo": float(np.quantile(means, tail)),
            "hi": float(np.quantile(means, 1.0 - tail)), "n": int(a.size)}


# ---------------------------------------------------------------------------
# The comparison
# ---------------------------------------------------------------------------

def compare_ood_scores(in_distribution: list, out_of_distribution: list, *,
                       test_folds: list[np.ndarray], grid: SilhouetteGrid = DEFAULT_GRID,
                       thickness: float = 0.1, n_components: int = 6, warn_p: float = 0.05,
                       reject_p: float = 0.01, seed: int = 0, n_boot: int = 2000) -> dict:
    """Both geometric OOD scorers on the identical split, and their AUCs.

    The protocol is the one the drag comparison uses, because a comparison of two OOD scores is only a
    comparison if both see the same reference shapes, the same held-out shapes and the same foreign family:

    1. For each fold, fit **both** scorers on that fold's training bodies only -- the shape-descriptor
       guardrail on the extruded prisms, the latent density on the rasterised fields -- and score the fold's
       held-out bodies and the whole out-of-distribution set with them.
    2. Anomaly score is ``1 - p`` for both, so "higher means more anomalous" is the same direction for the two.
    3. Report the AUC per fold (mean, spread, bootstrap over folds) and the AUC of the per-shape scores pooled
       over all samples (bootstrap over shapes), for both scorers, plus the paired difference of the per-fold
       AUCs with its own interval.

    Parameters
    ----------
    in_distribution : sequence of np.ndarray
        Closed polygons of the in-distribution family, from which **both** views are built by
        :func:`outline_views`. Polygons rather than precomputed fields, because the guardrail needs the body to
        extrude and a comparison of two representations must start from one description of the body.
    out_of_distribution : sequence of np.ndarray
        The out-of-distribution polygons, same convention.
    test_folds : list of np.ndarray
        Held-out indices into ``in_distribution``, one array per fold -- pass the same arrays the drag comparison
        used so that "the same split" is a fact of the data rather than of a sentence.
    grid : SilhouetteGrid, optional
        Lattice for the latent view.
    thickness : float, optional
        Prism depth for the mesh view.
    n_components : int, optional
        Shape-code length; default 6.
    warn_p, reject_p : float, optional
        Passed to both scorers, so their thresholds are the same too.
    seed, n_boot : int, optional
        Bootstrapping of every interval reported.

    Returns
    -------
    dict
        ``folds`` (per-fold rows with both AUCs), ``latent`` and ``shape_descriptors`` summaries (per-fold mean
        with interval, and the pooled-over-shapes AUC with its interval), ``difference`` and the per-shape
        anomaly scores behind the pooled numbers.
    """
    in_distribution = list(in_distribution)
    foreign = list(out_of_distribution)
    if not in_distribution or not foreign:
        raise ValueError("both an in-distribution and an out-of-distribution set are required")
    if not test_folds:
        raise ValueError("at least one held-out fold is required")

    view_in = outline_views(in_distribution, grid=grid, thickness=thickness)
    view_ood = outline_views(foreign, grid=grid, thickness=thickness)
    n, n_ood = len(in_distribution), len(foreign)

    lat_in = np.full((len(test_folds), n), np.nan)
    lat_ood = np.zeros((len(test_folds), n_ood))
    mesh_in = np.full((len(test_folds), n), np.nan)
    mesh_ood = np.zeros((len(test_folds), n_ood))
    rows = []

    for f, test in enumerate(test_folds):
        test = np.asarray(test, dtype=int)
        train = np.setdiff1d(np.arange(n), test)
        if len(train) < 3:
            raise ValueError(f"fold {f} leaves {len(train)} training shapes: too few for either density")

        latent = LatentGeometryOODGuardrail(
            ShapeCodeEncoder(n_components=n_components), warn_p=warn_p, reject_p=reject_p).fit(
                view_in["sdf"][train])
        lat_in[f, test] = latent.score_batch(view_in["sdf"][test])
        lat_ood[f] = latent.score_batch(view_ood["sdf"])

        guard = GeometryOODGuardrail(warn_p=warn_p, reject_p=reject_p).fit(
            [view_in["meshes"][i] for i in train])
        mesh_in[f, test] = np.array([guard.query(view_in["meshes"][i]).score for i in test])
        mesh_ood[f] = np.array([guard.query(m).score for m in view_ood["meshes"]])

        lat_fold = auroc_with_ci(1.0 - lat_in[f, test], 1.0 - lat_ood[f], n_boot=n_boot, seed=seed + f)
        mesh_fold = auroc_with_ci(1.0 - mesh_in[f, test], 1.0 - mesh_ood[f], n_boot=n_boot, seed=seed + f)
        rows.append({"fold": f, "n_test": int(len(test)),
                     "latent_auc": lat_fold["auc"], "latent_ci": lat_fold["ci"],
                     "shape_descriptor_auc": mesh_fold["auc"], "shape_descriptor_ci": mesh_fold["ci"],
                     "difference": lat_fold["auc"] - mesh_fold["auc"]})

    # pooled over shapes: each body scored once (its own fold, or the mean over the folds that scored it)
    pooled_lat_in = 1.0 - np.nanmean(lat_in, axis=0)
    pooled_lat_ood = 1.0 - lat_ood.mean(axis=0)
    pooled_mesh_in = 1.0 - np.nanmean(mesh_in, axis=0)
    pooled_mesh_ood = 1.0 - mesh_ood.mean(axis=0)
    lat_pool = auroc_with_ci(pooled_lat_in, pooled_lat_ood, n_boot=n_boot, seed=seed)
    mesh_pool = auroc_with_ci(pooled_mesh_in, pooled_mesh_ood, n_boot=n_boot, seed=seed)

    per_fold_lat = np.array([r["latent_auc"] for r in rows])
    per_fold_mesh = np.array([r["shape_descriptor_auc"] for r in rows])
    return {
        "folds": rows,
        "n_in_distribution": n,
        "n_out_of_distribution": n_ood,
        "n_folds": len(rows),
        "thickness": float(thickness),
        "n_components": int(n_components),
        "latent": {
            "per_fold": _bootstrap_mean_ci(per_fold_lat, n_boot=n_boot, seed=seed),
            "per_fold_std": float(per_fold_lat.std(ddof=1)) if len(per_fold_lat) > 1 else 0.0,
            "per_fold_min": float(per_fold_lat.min()),
            "per_fold_max": float(per_fold_lat.max()),
            "pooled": lat_pool,
            "anomaly_scores_in": pooled_lat_in.tolist(),
            "anomaly_scores_ood": pooled_lat_ood.tolist(),
            "p_value_scale": _p_value_scale(lat_in, lat_ood),
        },
        "shape_descriptors": {
            "per_fold": _bootstrap_mean_ci(per_fold_mesh, n_boot=n_boot, seed=seed),
            "per_fold_std": float(per_fold_mesh.std(ddof=1)) if len(per_fold_mesh) > 1 else 0.0,
            "per_fold_min": float(per_fold_mesh.min()),
            "per_fold_max": float(per_fold_mesh.max()),
            "pooled": mesh_pool,
            "anomaly_scores_in": pooled_mesh_in.tolist(),
            "anomaly_scores_ood": pooled_mesh_ood.tolist(),
            "p_value_scale": _p_value_scale(mesh_in, mesh_ood),
        },
        "difference": {
            "per_fold": _bootstrap_mean_ci(per_fold_lat - per_fold_mesh, n_boot=n_boot, seed=seed),
            "pooled": lat_pool["auc"] - mesh_pool["auc"],
            "latent_higher": bool(per_fold_lat.mean() > per_fold_mesh.mean()),
        },
        "acceptance": {
            "threshold": 0.9,
            "latent_pooled_auc": lat_pool["auc"],
            "latent_pooled_ci": lat_pool["ci"],
            "shape_descriptor_pooled_auc": mesh_pool["auc"],
            "shape_descriptor_pooled_ci": mesh_pool["ci"],
            "met": bool(lat_pool["auc"] >= 0.9),
            "met_within_ci": bool(lat_pool["ci"][0] >= 0.9),
        },
    }
