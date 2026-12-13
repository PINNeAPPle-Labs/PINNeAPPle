"""Splitting without leaking, and the audit that proves it did not.

Two properties carry this module: a split on a key leaves no value of that key on both sides, and a
normaliser fitted on the training rows produces a different number from one fitted on everything. The
second is the one that catches the subtle mistake — a scaler fitted on the whole dataset has already
seen the test set, and the error it reports afterwards is optimistic in a way nothing else reveals.
"""
from __future__ import annotations

import pytest

from pinneapple_data.leakage import (
    KEYS,
    apply_normalizer,
    audit,
    audit_all,
    fit_normalizer,
    split,
)


def _rows(n_geometries: int = 10, per_geometry: int = 3) -> list[dict]:
    rows = []
    for geometry in range(n_geometries):
        for sample in range(per_geometry):
            rows.append({
                "geometry_id": f"g{geometry}",
                "simulation_id": f"s{geometry}-{sample}",
                "group": "campaign-a" if geometry < 5 else "campaign-b",
                "drag": float(geometry) + 0.1 * sample,
                "lift": 2.0 * geometry + sample,
            })
    return rows


# --------------------------------------------------------------------------- the split


def test_a_split_on_a_key_leaves_no_key_on_both_sides():
    train, test = split(_rows(), by="geometry_id", fraction=0.3, seed=0)
    assert audit(train, test, by="geometry_id") == []


def test_the_split_keeps_every_row():
    rows = _rows()
    train, test = split(rows, by="geometry_id", fraction=0.3, seed=0)
    assert len(train) + len(test) == len(rows)


def test_the_split_puts_whole_groups_on_one_side():
    """Three samples of one geometry must travel together; splitting them is the leak."""
    train, test = split(_rows(), by="geometry_id", fraction=0.3, seed=0)
    for side in (train, test):
        counts: dict[str, int] = {}
        for row in side:
            counts[row["geometry_id"]] = counts.get(row["geometry_id"], 0) + 1
        assert set(counts.values()) == {3}


def test_the_fraction_is_respected_within_one_group():
    train, test = split(_rows(n_geometries=10), by="geometry_id", fraction=0.3, seed=0)
    assert len({row["geometry_id"] for row in test}) == 3


def test_the_same_seed_gives_the_same_split():
    first = split(_rows(), by="geometry_id", fraction=0.3, seed=7)
    second = split(_rows(), by="geometry_id", fraction=0.3, seed=7)
    assert [r["simulation_id"] for r in first[1]] == [r["simulation_id"] for r in second[1]]


def test_a_different_seed_gives_a_different_split():
    first = split(_rows(), by="geometry_id", fraction=0.3, seed=0)[1]
    second = split(_rows(), by="geometry_id", fraction=0.3, seed=1)[1]
    assert [r["simulation_id"] for r in first] != [r["simulation_id"] for r in second]


def test_a_random_split_is_refused_rather_than_assumed():
    """The fallback is the mistake: grouped data split at random measures memorisation."""
    with pytest.raises(ValueError, match="random split"):
        split(_rows(), by="", fraction=0.3)


def test_a_key_the_rows_do_not_carry_is_refused():
    with pytest.raises(KeyError):
        split(_rows(), by="not_a_key", fraction=0.3)


def test_a_fraction_outside_the_open_interval_is_refused():
    for bad in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            split(_rows(), by="geometry_id", fraction=bad)


def test_an_object_row_works_by_attribute():
    class Row:
        def __init__(self, geometry_id):
            self.geometry_id = geometry_id

    rows = [Row(f"g{i}") for i in range(6)]
    train, test = split(rows, by="geometry_id", fraction=0.5, seed=0)
    assert audit(train, test, by="geometry_id") == []


# --------------------------------------------------------------------------- the audit


def test_the_audit_names_the_leaked_keys():
    leaked = audit([{"geometry_id": "g1"}, {"geometry_id": "g2"}],
                   [{"geometry_id": "g2"}, {"geometry_id": "g3"}], by="geometry_id")
    assert leaked == ["g2"]


def test_the_audit_of_a_clean_split_is_empty():
    assert audit([{"geometry_id": "g1"}], [{"geometry_id": "g2"}], by="geometry_id") == []


def test_audit_all_reports_every_key_that_leaks():
    train = [{"geometry_id": "g1", "group": "a"}]
    test = [{"geometry_id": "g1", "group": "b"}]
    assert audit_all(train, test) == {"geometry_id": ["g1"]}


def test_audit_all_ignores_a_key_the_rows_do_not_carry():
    """A dataset without a time axis has no time-window leak; that is not a finding."""
    assert audit_all([{"geometry_id": "g1"}], [{"geometry_id": "g2"}], keys=("geometry_id", "time_window")) == {}


def test_the_keys_are_documented_with_what_each_one_protects_against():
    assert set(KEYS) == {"geometry_id", "simulation_id", "parameter", "time_window", "group"}
    for name, reason in KEYS.items():
        assert reason.strip(), name


# --------------------------------------------------------------------------- the normaliser


def test_the_normaliser_is_fitted_on_the_training_rows_only():
    """A scaler fitted on everything has already seen the test set."""
    rows = _rows()
    train, test = split(rows, by="geometry_id", fraction=0.3, seed=0)
    on_train = fit_normalizer(train, fields=["drag"])
    on_all = fit_normalizer(rows, fields=["drag"])
    assert on_train["drag"]["mean"] != pytest.approx(on_all["drag"]["mean"])


def test_the_normaliser_has_the_mean_and_the_standard_deviation():
    stats = fit_normalizer([{"x": 1.0}, {"x": 3.0}], fields=["x"])
    assert stats["x"]["mean"] == pytest.approx(2.0)
    assert stats["x"]["std"] == pytest.approx(1.0)


def test_a_constant_field_does_not_divide_by_zero():
    stats = fit_normalizer([{"x": 5.0}, {"x": 5.0}], fields=["x"])
    assert stats["x"]["std"] == 1.0


def test_fitting_on_nothing_is_refused():
    with pytest.raises(ValueError, match="nothing"):
        fit_normalizer([], fields=["x"])


def test_applying_the_normaliser_centres_the_training_rows():
    rows = [{"x": 1.0}, {"x": 3.0}]
    scaled = apply_normalizer(rows, fit_normalizer(rows, fields=["x"]))
    assert sum(row["x"] for row in scaled) == pytest.approx(0.0)


def test_applying_the_normaliser_does_not_change_the_rows_it_was_given():
    rows = [{"x": 1.0}]
    apply_normalizer(rows, fit_normalizer(rows, fields=["x"]))
    assert rows[0]["x"] == 1.0
