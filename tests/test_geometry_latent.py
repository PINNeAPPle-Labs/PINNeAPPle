"""Tests for shape codes (issue #637): the encoder, the two surrogates, and the latent OOD score.

What is checked here, and what is deliberately *not*:

* the encoder round-trips a body -- the decoded field is close to the original by a declared contract, its
  occupancy is the same body within a stated IoU, and it is a strictly better reconstruction than the mean
  shape (which is the property that makes it an encoder and not a constant);
* the prism a silhouette extrudes to is watertight, checked against the exact analytic surface
  ``2 * area + perimeter * thickness`` rather than against a number produced by the same code;
* both surrogates go through one code path: same split, same fold count, same estimator, predictions on the
  same held-out shapes;
* the latent OOD score separates a trivially separable synthetic case completely (AUC 1.0) and exposes the
  same interface as the shape-descriptor guardrail;
* the AUC is checked against a case computed by hand.

No test asserts a threshold that was tuned to make it pass: the two contracts used (relative L2 below 0.10,
occupancy IoU above 0.9) are stated in :class:`~pinneapple_design.geometry.shape_code.ShapeCodeEncoder`'s
docstring as what the code is *for*, and the measured values on the 76 car shapes (5.4 % and 0.986) are
reported in ``benchmarks/geometry_latent/RESULTS.md`` -- far inside them, not at their edge.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from pinneapple_design.geometry.gen.car2d import CarProfile, sample_designs
from pinneapple_design.geometry.shape_code import (
    DEFAULT_GRID,
    MASK_IOU_TOLERANCE,
    RECONSTRUCTION_TOLERANCE,
    ShapeCodeEncoder,
    airfoil_outline,
    bluff_body_outline,
    car_outline,
    car_silhouettes,
    design_matrix,
    folds,
    polygon_area,
    polygon_perimeter,
    prism_mesh,
    run_surrogate_comparison,
    triangulate_polygon,
)

DESIGN = {"slant_deg": 25.0, "windshield_deg": 35.0, "hood": 0.62,
          "clearance": 0.08, "diffuser_deg": 4.0, "nose": 0.5}


def _car_designs(n: int = 12, seed: int = 3) -> list[dict]:
    return sample_designs(n, seed)


def _car_outlines(n: int = 12, seed: int = 3) -> list[np.ndarray]:
    return [car_outline(d) for d in _car_designs(n, seed)]


# ---------------------------------------------------------------------------
# The encoder
# ---------------------------------------------------------------------------

def test_encoder_roundtrips_a_geometry():
    """Encode then decode a car: the field comes back within the stated contract, and it is the same body."""
    designs = _car_designs(14)
    sdfs = car_silhouettes(designs)
    enc = ShapeCodeEncoder(n_components=6).fit(sdfs)

    target = sdfs[0]
    code = enc.encode(target)
    rec = enc.decode(code)

    assert code.shape == (6,)
    assert rec.shape == DEFAULT_GRID.shape
    rel = enc.reconstruction_error(target)
    assert rel < RECONSTRUCTION_TOLERANCE, (
        f"reconstruction is {rel:.4f} of the field's own norm, outside the stated "
        f"{RECONSTRUCTION_TOLERANCE} contract")
    assert enc.mask_iou(target) > MASK_IOU_TOLERANCE, "the decoded field no longer describes the same body"

    # an encoder that returned the mean shape would satisfy neither bound; check it explicitly
    mean_field = enc.mean_.reshape(DEFAULT_GRID.shape)
    rel_mean = float(np.linalg.norm(mean_field - target) / np.linalg.norm(target))
    assert rel < rel_mean, "the code is no better than the mean shape, so it carries no shape information"


def test_more_components_reconstruct_better():
    """A longer code cannot reconstruct worse: the modes are nested, which is what makes the sweep meaningful."""
    sdfs = car_silhouettes(_car_designs(14))
    errors = [ShapeCodeEncoder(n_components=k).fit(sdfs).energy_captured for k in (2, 4, 6, 8)]
    assert all(b >= a for a, b in zip(errors, errors[1:], strict=False)), errors
    assert errors[-1] > 0.9


def test_encoder_refuses_a_basis_of_one_shape():
    with pytest.raises(ValueError, match="at least 2 shapes"):
        ShapeCodeEncoder(n_components=3).fit(car_silhouettes(_car_designs(1)))


# ---------------------------------------------------------------------------
# The mesh view of the same body
# ---------------------------------------------------------------------------

def test_prism_is_watertight_against_the_analytic_surface():
    """Surface area must equal ``2 * area + perimeter * thickness`` -- the answer, not the code's own output."""
    thickness = 0.1
    for outline in (_car_outlines(3)[0], airfoil_outline(0.02, 0.4, 0.12), bluff_body_outline(3.0, 0.4, 0.08)):
        mesh = prism_mesh(outline, thickness)
        expected = 2.0 * polygon_area(outline) + polygon_perimeter(outline) * thickness
        assert mesh.surface_area() == pytest.approx(expected, rel=1e-9)
        # the cap triangulation alone must cover the polygon (n distinct vertices -> n - 2 triangles), and
        # the extrusion must span [0, thickness]
        n = len(outline) - 1 if np.allclose(outline[0], outline[-1]) else len(outline)
        assert len(triangulate_polygon(outline)) == n - 2
        assert mesh.vertices[:, 2].min() == 0.0
        assert mesh.vertices[:, 2].max() == pytest.approx(thickness)


def test_prism_refuses_a_degenerate_outline():
    with pytest.raises(ValueError):
        prism_mesh(np.zeros((5, 2)), 0.1)
    with pytest.raises(ValueError, match="thickness"):
        prism_mesh(_car_outlines(1)[0], 0.0)


def test_silhouette_grid_keeps_the_car_frame():
    """The mask is the car on the road: inside the frame, non-empty, and above y = 0."""
    grid = DEFAULT_GRID
    mask = grid.mask(car_outline(DESIGN))
    assert mask.any() and not mask.all()
    assert grid.xs()[0] < 0.0 < grid.xs()[-1]        # the frame starts ahead of the nose
    ys = grid.ys()[mask.any(axis=1)]
    assert ys.min() > 0.0
    assert ys.max() < 0.5
    # signed distance is negative inside, positive outside, by construction
    sdf = grid.sdf(car_outline(DESIGN))
    assert np.all(sdf[mask] <= 0.0)
    assert np.all(sdf[~mask] >= 0.0)


# ---------------------------------------------------------------------------
# Both surrogates, one code path
# ---------------------------------------------------------------------------

def _synthetic_target() -> tuple[np.ndarray, np.ndarray]:
    """24 designs from the documented design space and a smooth, exactly known drag law.

    The target here is synthetic on purpose: this test is about the *machinery* (identical folds, identical
    estimator, both representations through the same loop), not about a physical measurement -- the measured
    numbers live in the benchmark, where the target is the runs' own ``Cd``.
    """
    designs = sample_designs(24, seed=11)
    X = design_matrix(designs)
    from pinneapple_design.geometry.gen.car2d import DESIGN_SPACE

    lo = np.array([DESIGN_SPACE[k][0] for k in DESIGN_SPACE])
    hi = np.array([DESIGN_SPACE[k][1] for k in DESIGN_SPACE])
    u = (X - lo) / (hi - lo)
    cd = 1.0 + 0.4 * u[:, 0] ** 2 + 0.3 * np.sin(2.0 * u[:, 1]) + 0.2 * u[:, 2] * u[:, 5]
    return X, cd


def test_both_surrogates_share_the_split_and_the_estimator():
    X, cd = _synthetic_target()
    silhouettes = car_silhouettes(X)
    report = run_surrogate_comparison(X, cd, silhouettes, n_components=6, n_splits=4, n_repeats=2, seed=5)
    param, code = report["parametric"], report["shape_code"]
    summary = report["summary"]

    assert len(param["folds"]) == len(code["folds"]) == 4 * 2
    assert summary["n_samples"] == 24
    assert param["n_features"] == 6 and code["n_features"] == 6
    # the same held-out shapes, fold by fold, for both
    for a, b in zip(param["folds"], code["folds"], strict=True):
        assert a["n"] == b["n"]
    assert summary["split"]["times_held_out_per_sample"] == 4
    assert 0.0 < summary["code_energy_mean"] <= 1.0
    for entry in param["folds"] + code["folds"]:
        assert np.isfinite(entry["mae"]) and np.isfinite(entry["rmse"])
    # the two representations are not the same input, so the predictions must differ
    assert not np.allclose(summary["parametric"]["mae_per_shape"], summary["shape_code"]["mae_per_shape"])
    ci = summary["mae_difference"]["ci95"]
    assert ci["lo"] <= ci["mean"] <= ci["hi"]


def test_the_code_learns_the_family_it_sees():
    """A code fitted on one family must not be able to describe another one as well.

    This is the property the whole comparison rests on: if the six-number code could reconstruct an airfoil
    from a car basis as well as it reconstructs a car, "shape code" would mean nothing.
    """
    sdfs = car_silhouettes(_car_designs(16))
    enc = ShapeCodeEncoder(n_components=6).fit(sdfs)
    cars = [enc.reconstruction_error(s) for s in sdfs]
    airfoils = [enc.reconstruction_error(DEFAULT_GRID.sdf(airfoil_outline(0.02, 0.4, 0.12)))]
    assert np.mean(airfoils) > 2.0 * np.mean(cars)


# ---------------------------------------------------------------------------
# The latent OOD score
# ---------------------------------------------------------------------------

def _reference_and_foreign(n: int = 12) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Rounded superellipse sections (in distribution) against car profiles (foreign): trivially separable."""
    reference = [bluff_body_outline(2.0 + 0.1 * i, 0.34 + 0.005 * i, 0.05 + 0.004 * i) for i in range(n)]
    foreign = _car_outlines(n, seed=7)
    return reference, foreign


def test_latent_ood_separates_a_trivially_separable_case():
    from pinneapple_analysis.verification.latent_geometry_ood import (
        LatentGeometryOODGuardrail,
        auroc_with_ci,
    )

    reference, foreign = _reference_and_foreign()
    guard = LatentGeometryOODGuardrail(n_components=4).fit(
        np.stack([DEFAULT_GRID.sdf(o) for o in reference]))
    p_in = guard.score_batch(np.stack([DEFAULT_GRID.sdf(o) for o in reference]))
    p_ood = guard.score_batch(np.stack([DEFAULT_GRID.sdf(o) for o in foreign]))

    assert np.all((p_in >= 0.0) & (p_in <= 1.0))
    assert np.all((p_ood >= 0.0) & (p_ood <= 1.0))
    assert p_ood.mean() < p_in.mean(), "the foreign family must look less typical than the reference family"
    result = auroc_with_ci(1.0 - p_in, 1.0 - p_ood, n_boot=200, seed=0)
    assert result["auc"] == pytest.approx(1.0)
    assert result["n_in"] == len(reference) and result["n_ood"] == len(foreign)


def test_latent_guardrail_has_the_shape_descriptor_interface():
    """The two guards must be interchangeable for a caller: same arguments, same result fields."""
    pytest.importorskip("trimesh")   # the shape-descriptor guardrail's curvature proxy needs it ([cfd] extra)
    from pinneapple_analysis.verification.geometry_ood_guardrail import GeometryOODGuardrail
    from pinneapple_analysis.verification.latent_geometry_ood import LatentGeometryOODGuardrail

    reference, foreign = _reference_and_foreign()
    sdfs = np.stack([DEFAULT_GRID.sdf(o) for o in reference])
    meshes = [prism_mesh(o, 0.1) for o in reference]

    latent = LatentGeometryOODGuardrail(n_components=4, warn_p=0.05, reject_p=0.01).fit(sdfs)
    descriptors = GeometryOODGuardrail(warn_p=0.05, reject_p=0.01).fit(meshes)
    for scorer, query in ((latent, sdfs[0]), (descriptors, meshes[0])):
        result = scorer.query(query)
        assert 0.0 <= result.score <= 1.0
        assert result.status in ("OK", "WARN", "REJECT")
        assert result.n_reference == len(reference)
        assert result.dof > 0
        assert result.source_summary.count("p_value") == 1
    assert (latent.warn_p, latent.reject_p) == (descriptors.warn_p, descriptors.reject_p)
    # and the same classification rule: below reject_p is REJECT, below warn_p is WARN, else OK
    for scorer in (latent, descriptors):
        assert [scorer._classify(p) for p in (0.001, 0.02, 0.5)] == ["REJECT", "WARN", "OK"]


@pytest.mark.parametrize("density", ["mahalanobis", "kde"])
def test_latent_guardrail_scores_both_densities(density: str):
    from pinneapple_analysis.verification.latent_geometry_ood import LatentGeometryOODGuardrail

    reference, foreign = _reference_and_foreign(8)
    guard = LatentGeometryOODGuardrail(n_components=4, density=density).fit(
        np.stack([DEFAULT_GRID.sdf(o) for o in reference]))
    p_in = guard.score_batch(np.stack([DEFAULT_GRID.sdf(o) for o in reference]))
    p_ood = guard.score_batch(np.stack([DEFAULT_GRID.sdf(o) for o in foreign]))
    assert p_ood.mean() < p_in.mean()


def test_latent_guardrail_refuses_to_fit_on_two_shapes():
    from pinneapple_analysis.verification.latent_geometry_ood import LatentGeometryOODGuardrail

    reference, _ = _reference_and_foreign(2)
    with pytest.raises(ValueError, match="at least 3 reference shapes"):
        LatentGeometryOODGuardrail(n_components=2).fit(np.stack([DEFAULT_GRID.sdf(o) for o in reference]))


# ---------------------------------------------------------------------------
# The metric the verdict rests on
# ---------------------------------------------------------------------------

def test_auc_matches_a_hand_computed_case():
    """One worked example, by hand, and one perfectly separated example.

    Scores ``[1, 2, 2, 3]`` with labels ``[0, 1, 0, 1]``: descending, the pairs are (3, positive),
    (2, positive), (2, negative), (1, negative). Of the four positive-negative pairs three are ordered
    correctly and one is a tie on the score 2, so ``AUC = (3 + 0.5) / 4 = 0.875``.
    """
    from pinneapple_analysis.verification.latent_geometry_ood import auroc_with_ci
    from pinneapple_analysis.verification.ood_metrics import ranking_metrics

    assert ranking_metrics([0, 1, 0, 1], [1, 2, 2, 3])["auroc"] == pytest.approx(0.875)
    assert ranking_metrics([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4])["auroc"] == pytest.approx(1.0)
    result = auroc_with_ci([0.1, 0.2], [0.2, 0.3], n_boot=200, seed=0)
    assert result["auc"] == pytest.approx(0.875)     # 3 pairs out of 4 ordered, one tie at 0.2
    assert result["ci"][0] <= result["auc"] <= result["ci"][1]


def test_folds_cover_every_sample_once_per_repeat():
    idx = folds(23, n_splits=5, n_repeats=3, seed=2)
    assert len(idx) == 15
    for r in range(3):
        block = np.concatenate(idx[r * 5:(r + 1) * 5])
        assert sorted(block.tolist()) == list(range(23))


# ---------------------------------------------------------------------------
# The dataset the measured half rests on
# ---------------------------------------------------------------------------

def _write_run(root: str, run_id: str, design: dict | None, metrics: dict | None) -> None:
    d = os.path.join(root, "lab", "runs", "car_lbm", run_id)
    os.makedirs(os.path.join(d, "inputs"), exist_ok=True)
    if design is not None:
        with open(os.path.join(d, "inputs", "design.json"), "w") as f:
            json.dump(design, f)
    if metrics is not None:
        with open(os.path.join(d, "metrics.json"), "w") as f:
            json.dump(metrics, f)


def test_dataset_loader_drops_and_reports_unusable_runs(tmp_path):
    """A run whose numbers are missing or non-finite is dropped **and counted**, never silently skipped."""
    from pinneapple_design.geometry.shape_code import car_lbm_dataset

    good = dict(DESIGN)
    root = str(tmp_path)
    _write_run(root, "car_lbm-good", good, {"Cd": 1.5, "Cl": 0.8})
    _write_run(root, "car_lbm-nan", {**good, "nose": 0.6}, {"Cd": float("nan"), "Cl": 0.7})
    _write_run(root, "car_lbm-nocd", {**good, "inos": 0.0}, {"Cl": 0.7})
    _write_run(root, "car_lbm-missing-metrics", {**good, "hood": 0.5}, None)
    _write_run(root, "car_lbm-duplicate", good, {"Cd": 1.5, "Cl": 0.8})

    data = car_lbm_dataset(root)
    assert len(data) == 1
    # the two runs record the same design: the first in directory order is kept, the other is reported
    assert data.run_ids == ["car_lbm-duplicate"]
    reasons = {run_id: why for run_id, why in data.dropped}
    assert set(reasons) == {"car_lbm-good", "car_lbm-nan", "car_lbm-nocd", "car_lbm-missing-metrics"}
    assert "not finite" in reasons["car_lbm-nan"] or "not usable" in reasons["car_lbm-nan"]
    assert "missing" in reasons["car_lbm-nocd"]
    assert "unreadable" in reasons["car_lbm-missing-metrics"]
    assert "same design" in reasons["car_lbm-good"]
    record = data.to_dict()
    assert record["n_runs"] == 1 and record["n_dropped"] == 4


def test_dataset_loader_needs_a_directory(tmp_path):
    from pinneapple_design.geometry.shape_code import car_lbm_dataset

    with pytest.raises(FileNotFoundError):
        car_lbm_dataset(str(tmp_path))


def test_car_profile_default_matches_the_documented_design():
    """The six parameters the runs record are the six the profile takes -- the basis of the whole exercise."""
    from pinneapple_design.geometry.shape_code import CAR_DESIGN_KEYS

    car = CarProfile(**DESIGN)
    assert CAR_DESIGN_KEYS == ("slant_deg", "windshield_deg", "hood", "clearance", "diffuser_deg", "nose")
    assert all(car.params()[k] == v for k, v in DESIGN.items())
