"""Frozen one-problem Arena admission with synthetic points and an inert evaluator."""

import numpy as np
import pytest


@pytest.fixture
def frozen_winner(monkeypatch):
    pytest.importorskip("torch")
    from pinneapple_arena import nas
    from pinneapple_neural.auto_surrogate import Result, Trial

    known = np.array([[0.0, 1.0], [1.0, 2.0]])
    transfers = []
    evaluations = []

    class DummyModel:
        def to(self, device):
            transfers.append(device)
            return self

    result = Result(
        best=Trial("vanilla_pinn", {}, 0.1, 0.0, seeds=(0,)),
        best_model=DummyModel(),
        metadata={
            "backend": "arena",
            "field_names": ["value"],
            "input_dim": 2,
            "used_grid_fingerprints": [nas._grid_fingerprint(known)],
        },
    )

    def evaluate(fitted, cfg, points, reference, fields, *, device):
        evaluations.append(points.copy())
        return {"pred": reference.copy(), "metrics": {"rel_value": 0.0}}

    monkeypatch.setattr(nas, "evaluate_model", evaluate)
    return result, known, transfers, evaluations


def _reference(points):
    return {
        "points": points,
        "reference": np.arange(len(points), dtype=float),
        "field_names": ["value"],
        "reference_origin": "synthetic",
    }


@pytest.mark.parametrize(
    "points",
    [
        [[0.0, 1.0], [1.0, 2.0], [0.0, 1.0]],
        [[4.0, 4.0], [5.0, 5.0], [4.0, 4.0]],
        [[3.0, 0.0], [3.0 + 1e-10, 0.0]],
        [[0.0, 3.0], [-0.0, 3.0]],
    ],
    ids=["known-row-dup", "disjoint-dup", "rounded-alias", "signed-zero"],
)
def test_duplicate_canonical_rows_refused_before_model_admission(frozen_winner, points):
    result, _, transfers, evaluations = frozen_winner
    with pytest.raises(ValueError, match="duplicate canonical coordinate rows"):
        result.evaluate(_reference(np.asarray(points)))
    assert transfers == []
    assert evaluations == []


@pytest.mark.parametrize("reorder", [False, True])
def test_existing_exact_grid_guard_is_preserved(frozen_winner, reorder):
    result, known, transfers, evaluations = frozen_winner
    points = known[::-1] if reorder else known
    with pytest.raises(ValueError, match="repeats a training or validation grid"):
        result.evaluate(_reference(points))
    assert transfers == []
    assert evaluations == []


@pytest.mark.parametrize(
    "points",
    [
        [[2.0, 4.0], [5.0, 6.0]],
        [[3.0, 2.0], [3.0 + 2e-9, 2.0]],
        [[9.0, 10.0]],
    ],
    ids=["disjoint", "distinct-after-rounding", "single-row"],
)
def test_unique_disjoint_reference_still_reaches_mock_evaluation(frozen_winner, points):
    result, _, transfers, evaluations = frozen_winner
    points = np.asarray(points)
    original = points.copy()
    report = result.evaluate(_reference(points))
    assert report["n_points"] == len(points)
    assert report["qualification"] == "NOT_ASSESSED"
    assert report["reference_origin"] == "synthetic"
    assert report["accuracy"] == 0.0
    assert transfers == ["cpu", "cpu"]
    assert len(evaluations) == 1
    np.testing.assert_array_equal(evaluations[0], original)
    np.testing.assert_array_equal(points, original)


def test_historical_grid_fingerprint_does_not_reject_duplicate_training_rows(frozen_winner):
    from pinneapple_arena import nas

    _, known, _, _ = frozen_winner
    repeated = np.concatenate([known, known[:1]])
    assert nas._grid_fingerprint(repeated) == nas._grid_fingerprint(repeated[::-1])
    assert nas._grid_fingerprint(repeated) != nas._grid_fingerprint(known)
