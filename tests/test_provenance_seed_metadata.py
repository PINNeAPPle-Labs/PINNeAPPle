"""Provenance seed typing with opaque, nonphysical records."""

import pytest

from pinneapple_data.provenance import data_hash_of_bytes, problems, require


def record(seed):
    return {
        "solver": "opaque-metadata-source",
        "library_version": "test-version",
        "seed": seed,
        "data_hash": data_hash_of_bytes(b"opaque civilian metadata"),
        "commit": "a" * 40,
    }


@pytest.mark.parametrize("seed", [True, False])
def test_boolean_is_not_an_integer_provenance_seed(seed):
    row = record(seed)
    assert problems(row) == [f"seed must be an integer or 'deterministic', got {seed!r}"]
    with pytest.raises(ValueError, match="seed must be an integer"):
        require(row)


@pytest.mark.parametrize("seed", [0, 7, -1, "deterministic"])
def test_valid_seed_rules_are_unchanged(seed):
    row = record(seed)
    assert problems(row) == []
    assert require(row) is row


@pytest.mark.parametrize("seed", [1.5, "unknown", None])
def test_existing_invalid_or_missing_seeds_still_fail(seed):
    row = record(seed)
    assert any(issue.startswith("seed") for issue in problems(row))
    with pytest.raises(ValueError, match="seed"):
        require(row)


def test_absent_seed_still_reports_missing():
    row = record(0)
    del row["seed"]
    assert any(issue.startswith("seed is missing") for issue in problems(row))
