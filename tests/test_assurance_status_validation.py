"""Generic evidence status metadata; no model, sensor, or physical inputs."""

import json
from enum import Enum

import pytest

from pinneapple_analysis.verification.pipeline_assurance import Check, Status, assess


class _OtherStatus(Enum):
    PASS = "pass"


@pytest.mark.parametrize(
    "unknown", ["unknown-label", "PASS", " pass", None, True, 1, [], {}, _OtherStatus.PASS]
)
def test_mixed_valid_and_unknown_status_fails_closed(unknown):
    checks = [
        Check("opaque-ready", "dataset", Status.PASS),
        Check("opaque-unavailable", "dataset", unknown),
    ]
    with pytest.raises(ValueError, match="Unknown check status.*opaque-unavailable"):
        assess([], checks)


@pytest.mark.parametrize("as_string", [False, True], ids=["enum", "wire-string"])
@pytest.mark.parametrize(
    ("status", "verdict", "coverage"),
    [
        (Status.PASS, "pass", 1.0),
        (Status.FAIL, "fail", 1.0),
        (Status.INCONCLUSIVE, "inconclusive", 1.0),
        (Status.NOT_RUN, "inconclusive", 0.5),
        (Status.NOT_APPLICABLE, "pass", 0.5),
    ],
)
def test_known_status_counts_coverage_and_verdict_are_preserved(
    status, verdict, coverage, as_string
):
    statuses = [Status.PASS, status]
    supplied = [s.value for s in statuses] if as_string else statuses
    checks = [Check(f"opaque-{i}", "dataset", s) for i, s in enumerate(supplied)]
    report = assess([], checks)
    expected = {s.value: statuses.count(s) for s in Status}
    assert report["counts"] == expected
    assert sum(report["counts"].values()) == len(checks)
    assert report["coverage"] == coverage
    assert report["verdict"] == verdict
    assert json.loads(json.dumps(report, allow_nan=False))["counts"] == expected


def test_empty_assessment_stays_inconclusive():
    report = assess([], [])
    assert report["verdict"] == "inconclusive"
    assert report["coverage"] == 0.0
    assert report["counts"] == {s.value: 0 for s in Status}
