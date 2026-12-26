"""Declaration-only location checks using opaque field metadata."""

import pytest

from pinneapple_analysis.verification.artifact_contracts import FieldContract, check_field_contracts
from pinneapple_analysis.verification.pipeline_assurance import Status, assess


def contract(location="opaque-a", unit="opaque-unit"):
    return FieldContract("dummy", unit, location=location)


def check(expected, actual):
    return check_field_contracts("field_extraction", [expected], [actual])[0]


@pytest.mark.parametrize("location", [None, "", " \t "])
@pytest.mark.parametrize("side", ["expected", "actual", "both"])
def test_missing_location_cannot_pass(location, side):
    expected = contract(location if side in ("expected", "both") else "opaque-a")
    actual = contract(location if side in ("actual", "both") else "opaque-a")
    result = check(expected, actual)
    assert result.status == Status.NOT_RUN
    assert result.evidence["mismatches"] == {}
    assert result.evidence["location_declarations"] == {
        "expected": "missing" if side in ("expected", "both") else "declared",
        "actual": "missing" if side in ("actual", "both") else "declared",
    }
    assert result.reason


@pytest.mark.parametrize("location", [False, 3, []])
@pytest.mark.parametrize("side", ["expected", "actual", "both"])
def test_invalid_location_type_fails_even_when_equal(location, side):
    expected = contract(location if side in ("expected", "both") else "opaque-a")
    actual = contract(location if side in ("actual", "both") else "opaque-a")
    result = check(expected, actual)
    assert result.status == Status.FAIL
    assert result.evidence["location_declarations"] == {
        "expected": "invalid" if side in ("expected", "both") else "declared",
        "actual": "invalid" if side in ("actual", "both") else "declared",
    }
    assert result.reason


def test_valid_and_default_locations_keep_existing_behavior():
    default = FieldContract("dummy", "opaque-unit")
    for field in (default, contract()):
        result = check(field, field)
        assert result.status == Status.PASS
        assert result.evidence == {"mismatches": {}}

    result = check(contract("opaque-a"), contract("opaque-b"))
    assert result.status == Status.FAIL
    assert result.evidence == {
        "mismatches": {"location": {"expected": "opaque-a", "actual": "opaque-b"}},
    }


def test_known_mismatch_takes_precedence_over_missing_location():
    result = check(contract(None, "opaque-unit-a"), contract("", "opaque-unit-b"))
    assert result.status == Status.FAIL
    assert result.evidence["mismatches"] == {
        "unit": {"expected": "opaque-unit-a", "actual": "opaque-unit-b"},
    }
    assert result.evidence["location_declarations"] == {"expected": "missing", "actual": "missing"}


def test_missing_required_field_and_duplicate_actual_fields_still_fail():
    field = contract()
    assert check_field_contracts("field_extraction", [field], [])[0].status == Status.FAIL
    assert check_field_contracts("field_extraction", [field], [field, field])[0].status == Status.FAIL

def test_ledger_never_approves_missing_or_invalid_location_evidence():
    valid = check(contract(), contract())
    missing = check(contract(None), contract(None))
    invalid = check(contract(False), contract(False))
    report = assess([], [valid, missing])
    assert report["verdict"] == "inconclusive"
    assert report["coverage"] == 0.5
    assert assess([], [valid, invalid])["verdict"] == "fail"
