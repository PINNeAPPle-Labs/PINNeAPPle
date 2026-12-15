"""How much does a new design look like the ones the surrogate learned from?

A surrogate answers for any geometry it is handed. The failure that costs the most
is the one where the geometry is nothing like the training set and the number
still comes back with the shape of a result: a commercial CAE platform SimAI answers it with a
*confidence level*, Simcenter and Altair with a *geometric similarity score*, and
this is that number.

The construction is deliberately built on what the repository already has:

* the geometry becomes a vector of dimensionless shape descriptors
  (:func:`geometry_embedding`) -- rotation and translation invariant, with the
  size in a single log term, so "same shape, other scale" reads as different but
  close, and "other shape, same scale" does not;
* the distance is the one to the **nearest** design of the training set, in the
  standardised descriptors: a design identical to one the model learned from is
  as similar as a design can be, and a density measure would not say that.
  :class:`pinneapple_analysis.uncertainty.applicability.ApplicabilityDomain`
  still supplies the in-range / sparse / outside status and the Mahalanobis
  p-value of :class:`pinneapple_analysis.trust.TrustGate`, which answer the
  neighbouring question ("is there a hole in the data here?");
* that distance becomes a number in [0, 1] through the **hold-out split**: the
  score is the share of that split sitting farther away. So 0.5 means "as far as
  the median design of the split", which is a statement a person can act on and
  which compares between models; a rescaled distance does neither.

A score is reported with every prediction and carried into the evidence report
through :meth:`GeometrySimilarity.to_check`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pinneapple_analysis.uncertainty.applicability import ApplicabilityDomain

__all__ = ["GeometrySimilarity", "geometry_embedding", "DESCRIPTORS", "describe_geometry"]

#: The shape descriptors, in the order the embedding carries them. Every one but
#: ``log_gyration`` is dimensionless, and every one is invariant to rotation and
#: translation: the moments are used through their eigenvalues, which a rotation
#: does not change, and never through a bounding box, which it does.
DESCRIPTORS = (
    "log_gyration",      # log of the radius of gyration, in model units: the size
    "flatness",          # sqrt of the smallest over the largest second moment
    "elongation",        # sqrt of the middle over the largest second moment
    "compactness",       # area^3 / volume^2, 36*pi for a sphere, larger for anything else
    "sphericity",        # area of the equal-volume sphere over the actual area
    "curvature_mean",    # mean absolute dihedral angle across shared edges, in radians
    "curvature_spread",  # standard deviation of the dihedral angle
    "face_count_log",    # log of the triangle count: a tessellation artefact, but a real one
)


def describe_geometry(vertices: Any, faces: Any) -> dict[str, float]:
    """The descriptors of a triangle surface, as a dict (see :data:`DESCRIPTORS`).

    Numpy only. The surface is used as given: an STL or a scan, not a B-rep, which
    is what a client actually has and what makes the descriptors comparable
    between a CAD export and a scanned part.
    """
    V = np.asarray(vertices, dtype=float)
    F = np.asarray(faces, dtype=np.int64)
    if V.ndim != 2 or V.shape[1] != 3:
        raise ValueError(f"vertices must be (n, 3); got {V.shape}")
    if F.ndim != 2 or F.shape[1] < 3:
        raise ValueError(f"faces must be (m, 3); got {F.shape}")
    tri = F[:, :3]
    p0, p1, p2 = V[tri[:, 0]], V[tri[:, 1]], V[tri[:, 2]]
    cross = np.cross(p1 - p0, p2 - p0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    total_area = float(areas.sum())
    volume = abs(float(np.einsum("ij,ij->i", p0, np.cross(p1, p2)).sum()) / 6.0)
    centred = V - V.mean(axis=0)
    second = np.clip(np.linalg.eigvalsh(centred.T @ centred / max(len(V), 1)), 0.0, None)
    largest = float(second[-1]) or 1.0
    gyration = float(np.sqrt(second.sum()))
    normals = cross / np.maximum(np.linalg.norm(cross, axis=1)[:, None], 1e-300)
    # The dihedral angle is measured across each shared edge: comparing a face with
    # itself would say nothing about how curved the surface is.
    shared: dict[tuple[int, int], list[int]] = {}
    for i, (a, b, c) in enumerate(tri.tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            shared.setdefault((min(u, v), max(u, v)), []).append(i)
    with np.errstate(invalid="ignore"):
        dihedral = np.array([np.arccos(np.clip(float(np.dot(normals[fs[0]], normals[fs[1]])), -1.0, 1.0))
                             for fs in shared.values() if len(fs) == 2])
    dihedral = dihedral[np.isfinite(dihedral)]
    sphere_area = (36.0 * np.pi) ** (1.0 / 3.0) * (volume ** (2.0 / 3.0)) if volume > 0 else 0.0
    return {
        "log_gyration": float(np.log(max(gyration, 1e-12))),
        "flatness": float(np.sqrt(second[0] / largest)) if largest > 0 else 0.0,
        "elongation": float(np.sqrt(second[1] / largest)) if largest > 0 else 0.0,
        "compactness": float(total_area ** 3 / volume ** 2) if volume > 0 else float(total_area),
        "sphericity": float(sphere_area / total_area) if total_area > 0 else 0.0,
        "curvature_mean": float(dihedral.mean()) if dihedral.size else 0.0,
        "curvature_spread": float(dihedral.std()) if dihedral.size else 0.0,
        "face_count_log": float(np.log(max(len(tri), 1))),
    }


def geometry_embedding(vertices: Any, faces: Any) -> np.ndarray:
    """The descriptor vector, in :data:`DESCRIPTORS` order."""
    d = describe_geometry(vertices, faces)
    return np.array([d[name] for name in DESCRIPTORS], dtype=float)


def _nearest(tree, Z: np.ndarray, *, skip_self: bool = False) -> np.ndarray:
    """Distance from each standardised row to its closest reference point.

    ``skip_self`` answers the leave-one-out question for rows that *are* the
    reference: the closest point of the same set is the point itself, and the
    distance wanted is the one to the nearest other.
    """
    k = 2 if skip_self else 1
    distance, _ = tree.query(Z, k=k)
    return np.asarray(distance)[:, -1] if distance.ndim == 2 else np.asarray(distance)


@dataclass
class GeometrySimilarity:
    """A calibrated 0-1 geometry similarity score. Build with :meth:`fit`.

    The distance that matters here is the one to the *nearest* design the model
    learned from, not the local density: a design identical to one in the
    training set is as similar as a design can be, and the k-NN density of the
    training set says nothing about that. The score is then the fraction of the
    calibration split that sits farther away than this design does, so 1.0 means
    "closer to the data than every design of the calibration split" and 0.5 means
    "as far as the median of the split". That is a statement a person can act on,
    and it is comparable between models, which a rescaled distance is not.
    ``scale`` is that median, kept for the report.
    """

    domain: ApplicabilityDomain
    calibration: np.ndarray
    level: float
    calibrated_on: str
    n_ref: int
    z_ref: np.ndarray = field(repr=False, default=None)
    _tree: Any = field(repr=False, default=None)

    @property
    def scale(self) -> float:
        """The distance that scores 0.5: the median of the calibration split."""
        return float(np.median(self.calibration))

    @classmethod
    def fit(cls, embeddings: Any, *, calibration: Any = None, names: Any = None,
            k: int = 5, level: float = 0.99) -> GeometrySimilarity:
        """Fit on ``embeddings`` and calibrate on ``calibration``.

        ``calibration`` should be designs the domain was **not** fitted on -- a
        hold-out split -- which is what makes 0.5 mean something. Passing the
        training set back in is accepted, because a small study has nothing else:
        the split is then compared with itself, each design against its nearest
        other, and ``calibrated_on`` records which of the two happened.
        """
        from scipy.spatial import cKDTree

        domain = ApplicabilityDomain.fit(embeddings, names=names, k=k, level=level)
        Z = (np.atleast_2d(np.asarray(embeddings, dtype=float)) - domain.center) / domain.scale
        tree = cKDTree(Z)
        if calibration is None:
            distances = _nearest(tree, Z, skip_self=True)
            on = f"reference set itself ({domain.n_ref} designs, leave-one-out)"
        else:
            Zc = (np.atleast_2d(np.asarray(calibration, dtype=float)) - domain.center) / domain.scale
            distances = _nearest(tree, Zc)
            on = f"hold-out split ({len(Zc)} designs)"
        distances = distances[np.isfinite(distances)]
        if distances.size == 0 or float(distances.max()) <= 0:
            raise ValueError("the calibration distances are degenerate (all zero); the split repeats the "
                             "reference exactly, so no design is farther from the data than another")
        return cls(domain=domain, calibration=np.sort(distances), level=float(level), calibrated_on=on,
                   n_ref=int(domain.n_ref), z_ref=Z, _tree=tree)

    # -- scoring ---------------------------------------------------------
    def nearest(self, embeddings: Any) -> np.ndarray:
        """Standardised distance from each row to the closest design of the reference set."""
        Xq = np.atleast_2d(np.asarray(embeddings, dtype=float))
        if Xq.shape[1] != self.z_ref.shape[1]:
            raise ValueError(f"query has {Xq.shape[1]} columns, the reference {self.z_ref.shape[1]}")
        Z = (Xq - self.domain.center) / self.domain.scale
        return _nearest(self._tree, Z)

    def scores(self, embeddings: Any) -> np.ndarray:
        """The score of every row: the share of the calibration split that is farther away."""
        distance = self.nearest(embeddings)
        n = len(self.calibration)
        # Interpolated rather than a step function: with a small split the raw
        # empirical distribution gives the same score to neighbouring designs, and
        # a score that cannot tell two designs apart is not worth reporting.
        share_closer = np.interp(distance, self.calibration, (np.arange(n) + 0.5) / n, left=0.0, right=1.0)
        return np.clip(1.0 - share_closer, 0.0, 1.0)

    def score(self, embedding: Any) -> float:
        """The score of one design."""
        return float(self.scores(np.atleast_2d(np.asarray(embedding, dtype=float)))[0])

    def assess(self, embeddings: Any) -> dict[str, Any]:
        """Per design: ``score``, ``nearest``, ``knn_distance``, ``status`` and ``mahalanobis_p``."""
        report = self.domain.assess(embeddings)
        report["nearest"] = self.nearest(embeddings)
        report["score"] = self.scores(embeddings)
        return report

    # -- reporting -------------------------------------------------------
    def to_check(self, score: float, *, limit: float = 0.9, name: str = "geometric similarity",
                 critical: bool = False):
        """A :class:`pinneapple_analysis.trust.trust_report.Check` for the evidence report."""
        from pinneapple_analysis.trust.trust_report import (
            CONTRADICTS,
            NOT_RUN,
            SUPPORTS,
            Check,
        )

        if score is None or not np.isfinite(score):
            return Check(name=name, status=NOT_RUN, critical=critical,
                         reason="no geometry was scored", source="GeometrySimilarity")
        return Check(name=name, status=SUPPORTS if score >= limit else CONTRADICTS,
                     critical=critical, value=float(score), limit=float(limit),
                     source=f"GeometrySimilarity, calibrated on the {self.calibrated_on}")

    def to_dict(self) -> dict[str, Any]:
        return {"domain": self.domain.to_dict(), "scale": self.scale, "level": self.level,
                "calibrated_on": self.calibrated_on, "n_ref": self.n_ref,
                "calibration_size": int(len(self.calibration))}
