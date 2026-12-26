"""Strict FieldBench gate evidence is numeric, not a truthy marker."""

import numpy as np
import pytest

from pinneapple_arena.fieldbench.tuning import _gate_evidence
from pinneapple_veriphysics.check_record import CheckReport, CheckResult
from pinneapple_veriphysics.findings import PASS


@pytest.mark.parametrize(
    "bad",
    [
        True,
        False,
        np.bool_(True),
        np.bool_(False),
        "0.1",
        0.1j,
        np.array(0.1),
        [0.1],
        float("nan"),
        float("inf"),
        float("-inf"),
        np.float32("nan"),
        np.float64("inf"),
    ],
)
@pytest.mark.parametrize("field", ["value", "threshold"])
def test_reject_nonreal_and_nonfinite_named_evidence(bad, field):
    fields = {"value": 0.1, "threshold": 0.2}
    fields[field] = bad
    report = CheckReport.of(
        "synthetic",
        [
            CheckResult("required-check", PASS, **fields, evidence=("opaque-token",)),
        ],
    )
    gate = _gate_evidence(report, ("required-check",))
    assert gate["passed"] is False
    assert gate["invalid"] == ["required-check"]
    assert gate["missing"] == []
    assert gate["qualification"] == "NOT_ASSESSED"
    # The original evidence remains visible, rather than being reclassified.
    result = gate["report"]["results"][0]
    assert result[field] is bad
    assert result["status"] == PASS
    assert result["evidence"] == ["opaque-token"]


@pytest.mark.parametrize(
    "value,threshold",
    [
        (0.1, 0.2),
        (1, None),
        (np.float32(0.1), np.float64(0.2)),
        (np.int64(1), np.int32(2)),
        (np.longdouble(1.0), None),
    ],
)
def test_real_finite_named_evidence_retains_semantics(value, threshold):
    report = CheckReport.of("synthetic", [CheckResult("required-check", PASS, value, threshold)])
    gate = _gate_evidence(report, ("required-check",))
    assert gate["passed"] is True
    assert gate["invalid"] == []
    assert gate["report"] == report.to_dict()
    assert gate["qualification"] == "NOT_ASSESSED"
