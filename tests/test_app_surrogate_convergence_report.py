"""Scalar-only convergence report regressions; no training or model execution."""

import json
import warnings

import pytest

from pinneapple_app.backend.core.surrogate_report import convergence_section, verdict


def _report(history):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        report = convergence_section(history)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    return report


def _display_verdict(convergence):
    # These are fabricated report metadata, not validation or qualification evidence.
    return verdict(
        {
            "convergence": convergence,
            "error": {"available": True, "rel_l2_pct": 0.1},
            "generalization": {"status": "good"},
            "physics_checks": [],
        }
    )


def test_flat_zero_loss_cannot_claim_a_tenfold_drop():
    report = _report([0.0] * 4)
    assert report["status"] == "stalled"
    assert report["reduction_factor"] is None
    assert report["orders_of_magnitude"] is None
    assert report["tail_relative_change_pct"] is None
    assert "undefined" in report["message"]
    assert _display_verdict(report)["status"] == "use_with_caution"


def test_rebound_from_zero_tail_is_not_flat():
    report = _report([10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.1])
    assert report["status"] == "oscillating"
    assert report["reduction_factor"] == pytest.approx(100.0)
    assert report["tail_relative_change_pct"] is None
    assert "zero" in report["message"]
    assert _display_verdict(report)["status"] == "use_with_caution"


@pytest.mark.parametrize("loss", [0.0, 1.0])
def test_single_loss_has_no_comparison(loss):
    report = _report([loss])
    assert report["status"] == "stalled"
    assert report["epochs"] == 1
    assert report["initial_loss"] == report["final_loss"] == loss
    assert report["reduction_factor"] is None
    assert report["orders_of_magnitude"] is None
    assert report["tail_relative_change_pct"] is None
    assert "one" in report["message"].lower()


@pytest.mark.parametrize(
    ("history", "status"),
    [
        ([], "not_run"),
        ([1.0, float("nan")], "diverged"),
        ([1.0, 2.0], "diverged"),
        ([10.0, 1.0, 0.1, 0.1, 0.1, 0.1], "converged"),
        ([10.0, 1.0, 0.0, 0.0, 0.0, 0.0], "converged"),
        ([1.0] * 4, "stalled"),
        ([10.0, 8.0, 4.0, 2.0, 1.0], "still_improving"),
        ([10.0, 1.0, 0.1, 0.1, 0.2, 0.2], "oscillating"),
    ],
)
def test_existing_convergence_labels_for_ordinary_histories(history, status):
    assert _report(history)["status"] == status
