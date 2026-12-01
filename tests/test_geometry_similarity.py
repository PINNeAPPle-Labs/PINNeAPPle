"""#560 -- a calibrated 0-1 geometric similarity score with every prediction.

The three acceptance criteria of the issue are the three tests at the top:
training designs score >= 0.9, a progressively deformed design scores strictly
less each step, and (1 - score) correlates positively with the true error.

No CAD, no GPU, no download: the descriptors are computed on triangle surfaces
built in the test, and the calibration is exercised on embeddings in the same
space a real study would produce.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import spearmanr

from pinneapple_analysis.trust.geometry_similarity import (
    DESCRIPTORS, GeometrySimilarity, describe_geometry, geometry_embedding,
)

RNG = np.random.default_rng(7)


# --------------------------------------------------------------------------- a mesh
def _box(size=(1.0, 0.2, 0.1), shear=0.0):
    """A closed box as a triangle surface; ``shear`` slides the top face sideways."""
    L, W, H = size
    V = np.array([[x, y, z] for x in (0.0, L) for y in (-W / 2, W / 2) for z in (-H / 2, H / 2)], float)
    V[V[:, 2] > 0, 0] += shear
    quads = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    F = []
    for a, b, c, d in quads:
        F += [[a, b, c], [a, c, d]]
    return V, np.asarray(F, dtype=np.int64)


BASE = (0.5, 0.3, 0.2)


def _family(shears):
    """A parametrised design family: the same box, sheared by ``shears``.

    This is what a study actually looks like -- one geometry, a parameter swept --
    and it is the only way the three acceptance criteria can be stated without
    hand-picking which design is "inside".
    """
    return np.asarray([geometry_embedding(*_box(BASE, shear=float(s))) for s in shears])


def _reference():
    """The designs the surrogate learned from: the family swept over its trained range."""
    return _family(np.linspace(0.0, 0.4, 60))


def _calibration():
    """A hold-out split of the same family, overlapping the trained range and just past it."""
    return _family(np.linspace(0.2, 0.8, 25))


# --------------------------------------------------------------------------- descriptors
def test_the_descriptors_are_rotation_and_translation_invariant():
    V, F = _box((1.0, 0.3, 0.2))
    theta = 0.7
    R = np.array([[np.cos(theta), -np.sin(theta), 0.0], [np.sin(theta), np.cos(theta), 0.0], [0.0, 0.0, 1.0]])
    moved = (V @ R.T) + np.array([5.0, -3.0, 2.0])
    assert geometry_embedding(moved, F) == pytest.approx(geometry_embedding(V, F), rel=1e-9)


def test_a_scaled_copy_keeps_its_shape_and_changes_its_size():
    base = describe_geometry(*_box((1.0, 0.3, 0.2)))
    scaled = describe_geometry(*_box((2.0, 0.6, 0.4)))
    shape = [k for k in DESCRIPTORS if k != "log_gyration"]
    for k in shape:
        assert scaled[k] == pytest.approx(base[k], rel=1e-9), k
    assert scaled["log_gyration"] - base["log_gyration"] == pytest.approx(np.log(2.0), rel=1e-9)


def test_a_sheared_box_is_a_different_shape():
    straight = describe_geometry(*_box((1.0, 0.2, 0.1)))
    bent = describe_geometry(*_box((1.0, 0.2, 0.1), shear=0.4))
    assert bent["curvature_mean"] > straight["curvature_mean"]


# --------------------------------------------------------------------------- acceptance 1
def test_training_designs_score_at_least_ninety_percent():
    reference = _reference()
    similarity = GeometrySimilarity.fit(reference, calibration=_calibration())
    assert np.all(similarity.scores(reference) >= 0.9)


# --------------------------------------------------------------------------- acceptance 2
def test_a_progressively_deformed_design_scores_less_each_step():
    reference = _reference()
    similarity = GeometrySimilarity.fit(reference, calibration=_calibration())
    shears = [0.4, 0.45, 0.5, 0.6, 0.7, 0.8]            # from the edge of the trained range outwards
    scores = [similarity.score(geometry_embedding(*_box(BASE, shear=s))) for s in shears]
    assert all(later < earlier for earlier, later in zip(scores, scores[1:])), scores
    assert scores[0] > 0.9 and scores[-1] < 0.5


# --------------------------------------------------------------------------- acceptance 3
def test_one_minus_the_score_tracks_the_true_error():
    reference = _family(np.linspace(0.0, 0.05, 60))
    similarity = GeometrySimilarity.fit(reference, calibration=_calibration())
    # A synthetic "truth": the error grows with how far the design sits from the data,
    # which is the only thing a similarity score can be expected to predict.
    probe = _family(np.linspace(0.0, 0.8, 40))
    report = similarity.assess(probe)
    error = np.asarray(report["nearest"], dtype=float) ** 1.5 + RNG.normal(0, 1e-3, len(probe))
    rho, p = spearmanr(1.0 - report["score"], error)
    assert rho > 0.8 and p < 1e-6, (rho, p)


# --------------------------------------------------------------------------- calibration
def test_the_scale_comes_from_the_hold_out_split():
    reference = _reference()
    holdout = _calibration()
    similarity = GeometrySimilarity.fit(reference, calibration=holdout)
    assert "hold-out" in similarity.calibrated_on
    assert similarity.score(geometry_embedding(*_box((0.5, 0.3, 0.2)))) > 0.0


def test_the_score_is_bounded_and_decreases_with_distance():
    similarity = GeometrySimilarity.fit(_reference(), calibration=_calibration())
    far = similarity.score(np.full(len(DESCRIPTORS), 1e6))
    near = similarity.score(_reference()[0])
    assert 0.0 <= far < 0.01 < near <= 1.0


def test_a_degenerate_calibration_is_refused():
    reference = np.zeros((10, len(DESCRIPTORS)))          # ten identical designs: every distance is zero
    with pytest.raises(ValueError):
        GeometrySimilarity.fit(reference, calibration=reference)


# --------------------------------------------------------------------------- the report
def test_the_score_becomes_a_check_in_the_evidence_report():
    similarity = GeometrySimilarity.fit(_reference(), calibration=_calibration())
    good = similarity.to_check(similarity.score(_reference()[0]))
    assert good.name == "geometric similarity" and good.status == "supports"
    assert good.value >= good.limit and "hold-out" in good.source

    poor = similarity.to_check(0.2)
    assert poor.status == "contradicts" and poor.critical is False

    absent = similarity.to_check(float("nan"))
    assert absent.status == "not_run"


def test_the_similarity_round_trips_to_a_dict():
    similarity = GeometrySimilarity.fit(_reference(), calibration=_calibration())
    payload = similarity.to_dict()
    assert payload["n_ref"] == 60 and payload["scale"] > 0 and payload["domain"]["k"] == 5
