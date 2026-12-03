"""E3 -- the split as an artifact: reproducible to the row, leak-aware, regime-aware, and carrying its normalizer."""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_data.contracts.models import Splits
from pinneapple_data.split_artifact import (
    PARTS,
    Normalization,
    SplitArtifact,
    SplitError,
    apply_splits,
    check_no_leakage,
    derive_groups,
    extrapolation_split,
    split_by_regime,
)


# ── 1. the same seed and the same data are the same split, to the row ──────────────────────────────────────
def test_the_split_survives_a_round_trip_through_its_file(tmp_path):
    artifact = SplitArtifact.make(200, method="random", seed=7, digest="d" * 64)
    path = artifact.save(tmp_path / "split.json")
    back = SplitArtifact.load(path)
    for part in PARTS:
        assert np.array_equal(back.indices[part], artifact.indices[part])
    assert back.digest == artifact.digest
    assert back.check(n=200, digest="d" * 64) is None


def test_two_splits_with_the_same_seed_are_the_same_and_two_seeds_are_not():
    a = SplitArtifact.make(100, seed=11)
    b = SplitArtifact.make(100, seed=11)
    c = SplitArtifact.make(100, seed=12)
    assert np.array_equal(a.indices["test"], b.indices["test"])
    assert not np.array_equal(a.indices["test"], c.indices["test"])


def test_a_split_refuses_to_apply_to_another_dataset():
    artifact = SplitArtifact.make(50, seed=3, digest="a" * 64)
    with pytest.raises(SplitError, match="not a split of this one"):
        artifact.check(digest="b" * 64)
    with pytest.raises(SplitError, match="made for 50 rows"):
        artifact.check(n=51)


def test_a_split_that_drops_rows_is_refused():
    artifact = SplitArtifact.make(10, seed=1, train=0.5, val=0.0, test=0.5)
    artifact.indices["test"] = artifact.indices["test"][:-3]
    with pytest.raises(SplitError, match="would be dropped"):
        artifact.check()


def test_a_row_in_two_parts_is_refused():
    artifact = SplitArtifact.make(10, seed=1)
    artifact.indices["test"] = np.concatenate([artifact.indices["test"], artifact.indices["train"][:1]])
    with pytest.raises(SplitError, match="shares"):
        artifact.check()


# ── 2. groups: the split that keeps a body on one side ─────────────────────────────────────────────────────
def test_the_same_body_under_four_conditions_is_one_group():
    geometry = np.array([[1.0, 2.0]] * 4 + [[3.0, 4.0]] * 4 + [[5.0, 6.0]] * 4)
    groups = derive_groups("geometry", geometry=geometry)
    assert len(set(groups.tolist())) == 3
    assert groups[0] == groups[3] != groups[4]


def test_a_group_split_does_not_leak_and_a_random_one_does():
    geometry = np.repeat(np.arange(20, dtype=float)[:, None], 3, axis=1)     # 20 bodies...
    geometry = np.tile(geometry, (3, 1))                                     # ...each under three conditions
    groups = derive_groups("geometry", geometry=geometry)
    assert len(set(groups.tolist())) == 20 and len(groups) == 60
    grouped = SplitArtifact.make(len(geometry), method="group", seed=5, groups=groups, group_kind="geometry")
    check_no_leakage(grouped, groups)                                     # no exception
    shuffled = SplitArtifact.make(len(geometry), seed=5)
    with pytest.raises(SplitError, match="span more than one part"):
        check_no_leakage(shuffled, groups)


def test_operation_groups_are_a_different_question_from_geometry_groups():
    bodies = np.array([[1.0], [2.0], [1.0], [2.0]])
    conditions = np.array([[10.0], [10.0], [20.0], [20.0]])
    by_body = derive_groups("geometry", geometry=bodies)
    by_condition = derive_groups("operation", operation=conditions)
    assert by_body[0] == by_body[2] and by_condition[0] == by_condition[1]


def test_case_groups_are_taken_as_given_and_unknown_kinds_are_refused():
    assert derive_groups("case", cases=["a", "a", "b"]).tolist() == ["a", "a", "b"]
    with pytest.raises(ValueError, match="unknown group kind"):
        derive_groups("phase", geometry=np.zeros((2, 2)))


# ── 3. regimes: whole bands, and the extrapolation split ───────────────────────────────────────────────────
LABELS = ["laminar"] * 30 + ["transitional"] * 10 + ["turbulent"] * 30


def test_a_regime_split_keeps_every_band_whole():
    artifact, parts = split_by_regime(LABELS, seed=3)
    for part in PARTS:
        rows = np.asarray(artifact[part])
        if rows.size:
            assert len(set(np.asarray(LABELS)[rows].tolist())) <= len(parts[part])


def test_the_bands_dealt_to_the_parts_are_the_bands_that_exist():
    _, parts = split_by_regime(LABELS, seed=3)
    dealt = sorted(sum(parts.values(), []))
    assert dealt == sorted(set(LABELS))
    assert sum(len(v) for v in parts.values()) == 3


def test_holding_a_band_out_is_the_extrapolation_split():
    artifact = extrapolation_split(LABELS, "turbulent", digest="c" * 64)
    assert artifact.method == "extrapolation"
    assert set(np.asarray(LABELS)[artifact.indices["test"]].tolist()) == {"turbulent"}
    assert set(np.asarray(LABELS)[artifact.indices["train"]].tolist()) == {"laminar", "transitional"}
    assert artifact.indices["val"].size == 0
    assert artifact.check() is None


def test_holding_out_a_band_that_does_not_exist_is_refused():
    with pytest.raises(SplitError, match="is not one of the bands"):
        extrapolation_split(LABELS, "supersonic")


def test_a_regime_artifact_records_which_band_went_where():
    artifact = SplitArtifact.by_regime(LABELS, seed=1, regime_name="reynolds_pipe")
    assert artifact.regimes["train"] or artifact.regimes["test"]
    assert "reynolds_pipe" in artifact.reason


# ── 4. normalization: fitted on the training rows, and it travels with the split ───────────────────────────
def test_the_normalizer_is_fitted_on_the_training_rows_only(tmp_path):
    values = np.arange(100.0).reshape(-1, 1)
    artifact = SplitArtifact.make(100, seed=2, digest="e" * 64)
    artifact.fit_normalization({"x": values})
    before = dict(artifact.normalization.stats["x"])
    poisoned = values.copy()
    poisoned[artifact.indices["test"]] = 1e6                               # a test value that must change nothing
    again = SplitArtifact.make(100, seed=2, digest="e" * 64).fit_normalization({"x": poisoned})
    assert again.normalization.stats["x"] == before


def test_the_normalizer_survives_the_file_and_normalizes_the_held_out_rows(tmp_path):
    values = np.arange(100.0).reshape(-1, 1)
    artifact = SplitArtifact.make(100, seed=2).fit_normalization({"x": values})
    back = SplitArtifact.load(artifact.save(tmp_path / "s.json"))
    normalized = back.apply_normalization("x", values)
    train = back.indices["train"]
    assert abs(float(np.mean(normalized[train]))) < 1e-9
    assert abs(float(np.std(normalized[train])) - 1.0) < 1e-9


def test_a_column_constant_in_training_does_not_divide_by_zero():
    artifact = SplitArtifact.make(10, seed=0).fit_normalization({"k": np.full((10, 1), 5.0)})
    stat = artifact.normalization.stats["k"]
    assert stat["constant"] is True and stat["std"] == 1.0
    assert np.allclose(artifact.apply_normalization("k", np.full(3, 5.0)), 0.0)


def test_normalizing_a_key_that_was_not_fitted_says_so():
    with pytest.raises(SplitError, match="no normalization"):
        Normalization().apply("missing", np.zeros(3))


# ── 5. the contract that nobody applied ────────────────────────────────────────────────────────────────────
def test_explicit_ids_become_row_numbers():
    artifact = apply_splits(Splits(train=["a", "b"], val=["c"], test=["d"]), 4, ids=["a", "b", "c", "d"])
    assert artifact.indices["train"].tolist() == [0, 1]
    assert artifact.indices["test"].tolist() == [3]
    assert artifact.method == "explicit"


def test_an_id_in_two_parts_is_a_leak_and_not_a_split():
    with pytest.raises(SplitError, match="that is a leak"):
        apply_splits(Splits(train=["a", "b"], test=["b"]), 2, ids=["a", "b"])


def test_an_unknown_id_is_refused_rather_than_dropped():
    with pytest.raises(SplitError, match="not among the"):
        apply_splits(Splits(train=["a"], test=["zzz"]), 2, ids=["a", "b"])


def test_fractions_leave_the_unassigned_rows_in_training():
    artifact = apply_splits(Splits(train=0.6, val=0.2, test=0.2), 10)
    assert len(artifact.indices["train"]) == 6
    assert len(artifact.indices["test"]) == 2
    assert artifact.check() is None


def test_fractions_that_do_not_add_up_are_refused():
    from pydantic import ValidationError
    with pytest.raises(ValidationError, match="sum to at most 1"):
        Splits(train=0.8, val=0.4)                 # the contract refuses at construction, which is the right place
    with pytest.raises(SplitError, match="neither explicit ids nor fractions"):
        apply_splits(Splits(), 10)


def test_a_time_split_does_not_shuffle_and_is_deterministic():
    artifact = SplitArtifact.make(20, method="time", seed=1)
    assert artifact.indices["train"].tolist() == list(range(16))
    assert artifact.indices["test"].tolist() == [18, 19]
