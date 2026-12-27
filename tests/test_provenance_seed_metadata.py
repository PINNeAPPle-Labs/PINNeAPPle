"""Provenance seed typing with opaque, nonphysical records."""

import numpy as np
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


@pytest.mark.parametrize(
    "seed",
    [
        np.array("deterministic"),
        np.array("deterministic", dtype=object),
        np.array(["deterministic"]),
        np.array(["deterministic"], dtype=object),
        np.array([["deterministic"]]),
        np.array(["deterministic", "deterministic"]),
        np.array(["deterministic", "other"], dtype=object),
        np.array([1, 2]),
        np.array([], dtype=str),
        np.array([], dtype=object),
        np.array(0),
        np.array([0]),
        np.array(0, dtype=object),
        np.array([False], dtype=object),
    ],
)
def test_array_seeds_are_refused_with_a_seed_diagnostic(seed):
    row = record(seed)
    assert problems(row) == [f"seed must be an integer or 'deterministic', got {seed!r}"]
    with pytest.raises(ValueError, match="incomplete provenance -- seed must be an integer"):
        require(row)


def test_numpy_string_scalar_sentinel_is_still_accepted():
    row = record(np.str_("deterministic"))
    assert problems(row) == []
    assert require(row) is row


@pytest.mark.parametrize(
    "seed", [np.int64(0), np.int64(-1), np.uint64(7), np.bool_(True), np.str_("unknown")]
)
def test_existing_numpy_integer_and_other_scalar_policy_is_unchanged(seed):
    row = record(seed)
    assert problems(row) == [f"seed must be an integer or 'deterministic', got {seed!r}"]
    with pytest.raises(ValueError, match="incomplete provenance -- seed must be an integer"):
        require(row)
