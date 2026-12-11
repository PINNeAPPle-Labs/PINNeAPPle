"""Where is a model's prediction reliable? Applicability gates on the inputs and a routing rule that sends the cases
the model cannot answer to the high-fidelity solver.

:class:`ApplicabilityDomain` is fitted on the model's reference data (its training or calibration inputs) and tells,
for every query point:

- ``outside``: an input lies outside the validity range (the declared bounds, or the range of the data);
- ``sparse``: inside the range, but the nearest reference points are farther than for ``level`` of the reference
  points themselves (k-nearest-neighbour distance in standardised inputs, leave-one-out on the reference): the model
  interpolates across a hole in its data;
- ``inside``: in range and as close to the data as the data are to each other.

The Mahalanobis p-value of :class:`pinneapple_analysis.trust.TrustGate` is reported as well (it flags points far from
the bulk of a roughly Gaussian cloud; the k-NN test also catches holes inside the range). A convex hull of the
reference inputs is computed when the input dimension allows it (``hull=True``, up to 8 inputs): a box accepts
corners where each parameter is in range but the combination was never run, the hull does not.

:meth:`ApplicabilityDomain.check` is the one call the rest of the library uses -- ``in_domain,
distance_to_the_nearest_training_point``. :meth:`ApplicabilityDomain.save` / :meth:`load` store the envelope
(reference inputs included) next to the trained model, so the gate travels with it instead of being rebuilt from
memory.

:func:`route_cases` combines the gate with the prediction interval: a case goes to the high-fidelity solver when it is
outside or sparse, when its interval is wider than the accuracy the decision needs, or when the interval straddles a
decision limit (the surrogate cannot tell on which side the case falls).
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

HULL_TOL = 1e-9


@dataclass
class ApplicabilityDomain:
    """k-NN density gate plus range gate (and a convex hull when it exists) on standardised inputs. Build with
    :meth:`fit`, or read back a saved one with :meth:`load`."""
    names: list[str]
    lo: np.ndarray
    hi: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    k: int
    level: float
    threshold: float
    n_ref: int
    bounds_source: str
    reference: np.ndarray | None = field(repr=False, default=None)
    hull_equations: np.ndarray | None = field(repr=False, default=None)
    _tree: cKDTree = field(repr=False, default=None)
    _gate: object = field(repr=False, default=None)

    @property
    def dim(self) -> int:
        return len(self.names)

    @classmethod
    def fit(cls, X_ref, names: Sequence[str] | None = None, bounds: Mapping[str, tuple[float, float]] | None = None,
            k: int = 5, level: float = 0.99, hull: bool = True) -> ApplicabilityDomain:
        """Fit on reference inputs ``X_ref`` (n, d). ``bounds`` (``{name: (lo, hi)}``) overrides the data range for
        the variables it names (e.g. a model card's validity range). ``hull=False`` skips the convex hull (a
        degenerate or high-dimensional cloud has no useful one)."""
        X = np.asarray(X_ref, dtype=float)
        if X.ndim != 2 or X.shape[0] < k + 2:
            raise ValueError(f"need a 2-D reference sample with more than {k + 1} rows; got {X.shape}")
        if not np.all(np.isfinite(X)):
            raise ValueError("the reference inputs contain NaN or infinite values")
        d = X.shape[1]
        names = list(names) if names is not None else [f"x{i}" for i in range(d)]
        if len(names) != d:
            raise ValueError(f"{len(names)} names for {d} columns")
        lo, hi = X.min(axis=0), X.max(axis=0)
        src = "range of the reference data"
        if bounds:
            used = [n for n in names if n in bounds]
            for n in used:
                i = names.index(n)
                lo[i], hi[i] = float(bounds[n][0]), float(bounds[n][1])
            if used:
                src = "declared validity range" + ("" if len(used) == d else " (data range for the other inputs)")
        center = X.mean(axis=0)
        scale = X.std(axis=0)
        scale = np.where(scale > 0, scale, np.where(hi > lo, (hi - lo) / np.sqrt(12.0), 1.0))
        Z = (X - center) / scale
        dist, _ = cKDTree(Z).query(Z, k=k + 1)               # first neighbour is the point itself
        threshold = float(np.quantile(dist[:, -1], level))
        return cls._build(X, names, lo, hi, center, scale, k, level, threshold, src, hull=hull)

    @classmethod
    def _build(cls, X: np.ndarray, names: list[str], lo, hi, center, scale, k: int, level: float, threshold: float,
               bounds_source: str, hull: bool = True) -> ApplicabilityDomain:
        """The gate from its parts: rebuilds the k-NN tree, the convex hull and the Mahalanobis test from the
        reference inputs, so a loaded envelope behaves exactly like a fitted one."""
        import torch

        from pinneapple_analysis.trust.trust_gate import TrustGate
        Z = (X - center) / scale
        equations = None
        if hull and 1 < len(names) <= 8 and X.shape[0] >= len(names) + 2:
            try:
                from scipy.spatial import ConvexHull
                equations = ConvexHull(Z).equations                   # A z + b <= 0 inside
            except Exception:  # noqa: BLE001 - a degenerate (coplanar, collinear) cloud has no hull to test
                equations = None
        gate = TrustGate(ood_level=1.0 - level).fit(torch.as_tensor(Z))
        return cls(names=names, lo=np.asarray(lo, float), hi=np.asarray(hi, float),
                   center=np.asarray(center, float), scale=np.asarray(scale, float), k=int(k),
                   level=float(level), threshold=float(threshold), n_ref=int(X.shape[0]),
                   bounds_source=bounds_source, reference=X, hull_equations=equations,
                   _tree=cKDTree(Z), _gate=gate)

    def _standardise(self, X) -> np.ndarray:
        Xq = np.atleast_2d(np.asarray(X, dtype=float))
        if Xq.ndim != 2 or Xq.shape[1] != self.dim:
            raise ValueError(f"query has {Xq.shape[-1] if Xq.ndim == 2 else '?'} columns, the domain {self.dim}")
        return (np.nan_to_num(Xq) - self.center) / self.scale

    def in_hull(self, X) -> np.ndarray:
        """Convex-hull membership per row (all True when no hull was built)."""
        Xq = np.atleast_2d(np.asarray(X, dtype=float))
        if self.hull_equations is None:
            return np.ones(Xq.shape[0], dtype=bool)
        Z = self._standardise(Xq)
        return np.all(Z @ self.hull_equations[:, :-1].T + self.hull_equations[:, -1] <= HULL_TOL, axis=1)

    def check(self, X) -> tuple[np.ndarray, np.ndarray]:
        """``(in_domain, distance)`` per row: in domain means inside the validity range, inside the convex hull when
        one was built and not sparse (the nearest reference points are as close as the reference points are to each
        other, at ``level``). ``distance`` is the standardised distance to the nearest reference input: the smaller,
        the more the model is interpolating between cases it was trained on."""
        a = self.assess(X)
        in_domain = a["status"] == "inside"
        if "in_hull" in a:
            in_domain = in_domain & a["in_hull"]
        dist, _ = self._tree.query(self._standardise(X), k=1)
        return in_domain, np.asarray(dist, dtype=float).reshape(-1)

    def assess(self, X) -> dict:
        """Per query row: ``status`` (inside / sparse / outside), ``in_range``, ``out_of_range`` (names),
        ``in_hull`` (only when a hull was built), ``knn_distance`` (standardised), ``density_ratio`` (threshold /
        distance: >= 1 is as dense as the data), ``neighbours_within`` (reference points within the threshold
        radius) and ``mahalanobis_p``."""
        Xq = np.atleast_2d(np.asarray(X, dtype=float))
        if Xq.ndim != 2 or Xq.shape[1] != self.dim:
            raise ValueError(f"query has {Xq.shape[-1] if Xq.ndim == 2 else '?'} columns, the domain {self.dim}")
        span = np.where(self.hi > self.lo, self.hi - self.lo, 1.0)
        tol = HULL_TOL * span
        below, above = Xq < self.lo - tol, Xq > self.hi + tol
        bad = below | above | ~np.isfinite(Xq)
        Z = self._standardise(Xq)
        dist, _ = self._tree.query(Z, k=min(self.k, self.n_ref))   # k may exceed n_ref on a tiny reference set
        knn = dist[:, -1] if dist.ndim == 2 else dist
        within = np.array([len(v) for v in self._tree.query_ball_point(Z, r=self.threshold)])
        p = self._gate.ood_p_values(Z)
        in_range = ~bad.any(axis=1)
        status = np.where(~in_range, "outside", np.where(knn > self.threshold, "sparse", "inside"))
        out = {"status": status, "in_range": in_range,
               "out_of_range": [[self.names[j] for j in np.nonzero(r)[0]] for r in bad],
               "knn_distance": knn, "density_ratio": self.threshold / np.maximum(knn, 1e-300),
               "neighbours_within": within, "mahalanobis_p": p}
        if self.hull_equations is not None:
            out["in_hull"] = np.all(Z @ self.hull_equations[:, :-1].T + self.hull_equations[:, -1] <= HULL_TOL,
                                    axis=1)
        return out

    def to_dict(self) -> dict:
        return {"names": self.names, "lo": self.lo.tolist(), "hi": self.hi.tolist(), "k": self.k,
                "level": self.level, "threshold": self.threshold, "n_ref": self.n_ref,
                "bounds_source": self.bounds_source, "hull": self.hull_equations is not None,
                "distance_units": "standard deviations of the reference inputs"}

    def to_full_dict(self) -> dict:
        """The envelope *and* the reference inputs it was fitted on -- what :meth:`save` writes and :meth:`from_dict`
        needs. Raises for a domain built without one, which could not answer a query after a reload."""
        if self.reference is None:
            raise RuntimeError("this domain carries no reference inputs; fit it with ApplicabilityDomain.fit so it "
                               "can be saved with the model")
        d = self.to_dict()
        d["center"] = self.center.tolist()
        d["scale"] = self.scale.tolist()
        d["reference"] = np.asarray(self.reference, dtype=float).tolist()
        return d

    def save(self, path: str) -> str:
        """Write the envelope to ``path`` (JSON: the configuration, the range and the reference inputs it was fitted
        on), so it can be stored next to the trained model; :meth:`load` rebuilds an identical gate from it."""
        d = self.to_full_dict()
        with open(path, "w") as f:
            json.dump(d, f, indent=1)
        return path

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ApplicabilityDomain:
        """Rebuild an envelope from :meth:`to_full_dict` (or from a file read by the caller), refitting the k-NN
        tree, the convex hull and the Mahalanobis test on the reference inputs it carries."""
        X = np.asarray(d["reference"], dtype=float)
        names = list(d["names"])
        if X.ndim != 2 or X.shape[1] != len(names):
            raise ValueError(f"reference inputs {X.shape} do not match {len(names)} names")
        return cls._build(X, names, d["lo"], d["hi"], d["center"], d["scale"], int(d["k"]), float(d["level"]),
                          float(d["threshold"]), str(d.get("bounds_source", "")), hull=bool(d.get("hull", True)))

    @classmethod
    def load(cls, path: str) -> ApplicabilityDomain:
        """Read back an envelope written by :meth:`save`."""
        with open(path) as f:
            return cls.from_dict(json.load(f))


def route_cases(status, pred, lower, upper, tolerance: float | None = None,
                limits: tuple[float | None, float | None] | None = None) -> list[dict]:
    """Routing rule, one entry per case: ``{"route": "surrogate" | "high_fidelity", "reasons": [...]}``.

    A case goes to the high-fidelity solver when (any of) its inputs are ``outside`` the validity range, its
    neighbourhood is ``sparse``, its interval half-width exceeds ``tolerance`` (the accuracy the decision needs, in
    output units), or the interval contains a limit of ``limits = (lo, hi)`` (the decision is not determined).
    """
    status = np.asarray(status)
    pred, lower, upper = (np.asarray(a, dtype=float) for a in (pred, lower, upper))
    lo_lim, hi_lim = limits if limits is not None else (None, None)
    out = []
    for i in range(status.size):
        codes, reasons = [], []
        if status[i] == "outside":
            codes.append("outside_range")
            reasons.append("outside the validity range")
        elif status[i] == "sparse":
            codes.append("sparse_data")
            reasons.append("few reference data nearby (k-NN distance above the reference level)")
        half = (upper[i] - lower[i]) / 2.0
        if tolerance is not None and half > tolerance:
            codes.append("too_uncertain")
            reasons.append(f"interval half-width {half:.4g} > tolerance {tolerance:.4g}")
        for lim, side in ((lo_lim, "lower"), (hi_lim, "upper")):
            if lim is not None and lower[i] <= lim <= upper[i]:
                codes.append("straddles_limit")
                reasons.append(f"interval contains the {side} limit {lim:.4g}: pass/fail undetermined")
        verdict = None
        if not reasons and (lo_lim is not None or hi_lim is not None):
            ok = (lo_lim is None or lower[i] > lo_lim) and (hi_lim is None or upper[i] < hi_lim)
            verdict = "meets limits" if ok else "violates limits"
        out.append({"route": "high_fidelity" if reasons else "surrogate", "codes": codes, "reasons": reasons,
                    "verdict": verdict})
    return out


ROUTE_CODES = {"outside_range": "outside the validity range", "sparse_data": "sparse reference data",
               "too_uncertain": "interval wider than the tolerance", "straddles_limit": "interval contains a limit"}


def routing_summary(routes: Sequence[dict]) -> dict:
    """Counts of each route and of each reason code (a case can have several)."""
    n = len(routes)
    hf = sum(r["route"] == "high_fidelity" for r in routes)
    why = {c: sum(c in r["codes"] for r in routes) for c in ROUTE_CODES}
    return {"n": n, "high_fidelity": hf, "surrogate": n - hf, "share_high_fidelity": hf / n if n else 0.0,
            "reasons": {c: k for c, k in why.items() if k}}


__all__ = ["ApplicabilityDomain", "route_cases", "routing_summary", "ROUTE_CODES"]
