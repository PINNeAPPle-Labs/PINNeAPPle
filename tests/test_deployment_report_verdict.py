"""Metadata-only regressions for the deployment report's tolerance verdict."""

from fractions import Fraction

import numpy as np
import pytest

from pinneapple_analysis.surrogate.deploy import DeploymentReport


def report(error, tolerance):
    return DeploymentReport(
        method="metadata-fixture",
        tolerance=tolerance,
        relative_l2=error,
        max_abs=0.1,
        latency_float_ms=2.0,
        latency_compressed_ms=1.0,
        bytes_float=10,
        bytes_compressed=5,
        rows=1,
        details={"source": "fixture"},
    )


@pytest.mark.parametrize(
    "bad",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        -0.1,
        False,
        True,
        np.bool_(False),
        np.bool_(True),
        np.float32("nan"),
        np.float64("inf"),
        np.float32(-0.1),
        None,
        "0.1",
        0.1 + 0j,
        np.array(0.1),
        np.array([0.1]),
        np.array([0.1, 0.2]),
    ],
)
@pytest.mark.parametrize("field", ["error", "tolerance"])
def test_invalid_metadata_never_attests_tolerance(bad, field):
    error, tolerance = (bad, 0.25) if field == "error" else (0.0, bad)
    r = report(error, tolerance)
    assert r.within_tolerance is False
    assert r.to_dict()["within_tolerance"] is False


def test_two_infinite_values_do_not_attest_tolerance():
    r = report(float("inf"), float("inf"))
    assert r.within_tolerance is False
    assert r.to_dict()["within_tolerance"] is False


def test_two_negative_values_do_not_attest_tolerance():
    r = report(-0.2, -0.1)
    assert r.within_tolerance is False
    assert r.to_dict()["within_tolerance"] is False


@pytest.mark.parametrize(
    "error,tolerance,expected",
    [
        (0.0, 0.0, True),
        (-0.0, 0.0, True),
        (0, 0, True),
        (0.125, 0.25, True),
        (0.25, 0.25, True),
        (0.5, 0.25, False),
        (np.float32(0.125), np.float64(0.25), True),
        (np.int64(0), np.float16(0.0), True),
        (np.longdouble(0.5), np.longdouble(0.25), False),
        (Fraction(1, 8), Fraction(1, 4), True),
        (10**400, 10**400, True),
    ],
)
def test_valid_real_metadata_keeps_existing_comparison(error, tolerance, expected):
    r = report(error, tolerance)
    assert r.within_tolerance is expected
    assert r.to_dict()["within_tolerance"] is expected


def test_report_fields_and_ratios_are_unchanged():
    r = report(0.125, 0.25)
    assert r.to_dict() == {
        **r.__dict__,
        "speedup": 2.0,
        "size_ratio": 2.0,
        "within_tolerance": True,
    }
