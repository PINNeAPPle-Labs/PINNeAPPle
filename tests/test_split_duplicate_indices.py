"""Opaque split index metadata checks; no datasets or split generation."""

from __future__ import annotations

import pytest

from pinneapple_data.split_artifact import PARTS, SplitArtifact, SplitError


def _artifact(indices, *, n=3):
    return SplitArtifact(indices=indices, method="explicit", seed=0, digest="a" * 64, n=n)


@pytest.mark.parametrize("part", PARTS)
def test_duplicate_row_in_a_partition_is_refused(part):
    # Every unique row remains covered, so a check using only sets misses the duplicate.
    indices = {"train": [0], "val": [1], "test": [2]}
    indices[part] *= 2
    artifact = _artifact(indices)
    with pytest.raises(SplitError, match=rf"'{part}'.*duplicate"):
        artifact.check(n=3, digest="a" * 64)


@pytest.mark.parametrize("part", PARTS)
def test_empty_and_singleton_partitions_remain_valid(part):
    indices = {name: [] for name in PARTS}
    indices[part] = [0]
    assert _artifact(indices, n=1).check() is None


def test_all_partitions_may_be_empty_for_zero_rows():
    assert _artifact({}, n=0).check() is None


def test_distinct_indices_remain_valid_when_unsorted():
    artifact = _artifact({"train": [2, 0], "test": [1]})
    assert artifact.check() is None


@pytest.mark.parametrize(
    ("indices", "n", "message"),
    [
        ({"train": [0], "val": [0, 1], "test": [2]}, 3, "shares"),
        ({"train": [-1], "val": [1], "test": [2]}, 3, "outside"),
        ({"train": [0], "val": [3], "test": [2]}, 3, "outside"),
        ({"train": [0], "test": [2]}, 3, "would be dropped"),
    ],
)
def test_existing_index_guards_are_preserved(indices, n, message):
    with pytest.raises(SplitError, match=message):
        _artifact(indices, n=n).check()


def test_row_count_guard_is_preserved():
    artifact = _artifact({"train": [0], "val": [1], "test": [2]})
    with pytest.raises(SplitError, match="made for 3 rows"):
        artifact.check(n=4)


def test_digest_guard_is_preserved():
    artifact = _artifact({"train": [0], "val": [1], "test": [2]})
    with pytest.raises(SplitError, match="not a split of this one"):
        artifact.check(digest="b" * 64)
