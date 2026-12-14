"""Phase 17: five ways to cut a dataset, and a leakage test for each one.

The criterion is not "there are five splitters". It is that each split can be *shown* not to leak what it
claims to protect: a geometry split never shows a body twice, a temporal split never lets a test row precede
a training one, a parameter split never trains inside the band it holds out, and a fidelity split never
trains at the level it tests at. Each test below makes the corresponding leak happen on purpose and watches
the audit catch it -- a splitter that refuses nothing would pass a test that only checks it returned two
lists.

The last group is out-of-distribution evaluation: how far the held-out part sits outside the training range,
which is the number that decides whether a held-out score is an answer about a regime or about the sample.
"""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_data.leakage import (
    audit,
    fidelity_split,
    parameter_split,
    temporal_split,
)
from pinneapple_data.split_artifact import (
    DomainReport,
    SplitArtifact,
    SplitError,
    check_no_leakage,
    derive_groups,
    operating_domain,
)


def _rows(n: int = 60, geometries: int = 6) -> list[dict]:
    """n rows over a handful of geometries and three fidelities, with a parameter sweep and a clock."""
    rows = []
    for i in range(n):
        rows.append({
            "i": i,
            "geometry_id": f"g{i % geometries}",
            "parameter": 0.5 + i / n,                  # a sweep from 0.5 to 1.5
            "fidelity": ("coarse", "medium", "fine")[i % 3],
            "time": float(i),
        })
    return rows


# ── 1. geometry ───────────────────────────────────────────────────────────────────────────────────────────
def test_a_geometry_split_leaks_nothing_and_a_random_one_does():
    rows = _rows()
    groups = [row["geometry_id"] for row in rows]

    grouped = SplitArtifact.make(len(rows), method="group", seed=1, groups=groups, group_kind="geometry")
    check_no_leakage(grouped, groups)                     # the split this exists for: it holds
    assert grouped.group_overlap(groups) == {}

    shuffled = SplitArtifact.make(len(rows), method="random", seed=1)
    with pytest.raises(SplitError, match="span more than one part"):
        check_no_leakage(shuffled, groups)
    leaked = shuffled.group_overlap(groups)
    assert leaked and all(len(parts) > 1 for parts in leaked.values())


# ── 2. group (a key the caller supplies) ─────────────────────────────────────────────────────────────────
def test_a_group_split_by_derived_geometry_leaves_no_row_of_one_body_on_both_sides():
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(5, 3))
    geometry = np.repeat(centres, 8, axis=0)              # five shapes, eight conditions each
    groups = derive_groups("geometry", geometry=geometry)
    assert len(set(groups)) == 5

    artifact = SplitArtifact.make(len(geometry), method="group", seed=3, groups=groups, group_kind="geometry")

    check_no_leakage(artifact, groups)
    assert artifact.group_overlap(groups) == {}


def test_a_case_split_keeps_every_case_together():
    cases = [f"run{i // 3}" for i in range(30)]
    groups = derive_groups("case", cases=cases)

    artifact = SplitArtifact.make(len(cases), method="group", seed=0, groups=groups, group_kind="case")

    check_no_leakage(artifact, groups)


# ── 3. temporal ──────────────────────────────────────────────────────────────────────────────────────────
def test_a_temporal_split_puts_every_training_row_before_every_test_row():
    rows = _rows()

    train, test = temporal_split(rows, by="time", fraction=0.25, gap=0)

    assert train and test
    assert max(row["time"] for row in train) < min(row["time"] for row in test)


def test_a_temporal_split_drops_the_shared_boundary_by_default():
    """The first test row continues the last training row: adjacent windows of one trajectory share it."""
    rows = _rows()

    train, test = temporal_split(rows, by="time", fraction=0.25)          # gap=1

    assert min(row["time"] for row in test) - max(row["time"] for row in train) == 2.0


def test_a_temporal_split_refuses_rows_that_are_not_in_time_order():
    rows = _rows()
    rows[10], rows[20] = rows[20], rows[10]              # one row out of order, the rest still sorted

    with pytest.raises(ValueError, match="not in time order"):
        temporal_split(rows, by="time", fraction=0.2)


def test_a_temporal_split_refuses_a_fraction_that_empties_a_side():
    rows = _rows(n=5)

    with pytest.raises(ValueError, match="both sides need at least one row"):
        temporal_split(rows, by="time", fraction=0.9, gap=0)


# ── 4. parameter ─────────────────────────────────────────────────────────────────────────────────────────
def test_a_parameter_split_trains_outside_the_band_it_holds_out():
    rows = _rows()

    train, test = parameter_split(rows, by="parameter", hold_out=(1.0, 1.2))

    assert test and train
    assert all(1.0 <= row["parameter"] <= 1.2 for row in test)
    assert all(row["parameter"] < 1.0 or row["parameter"] > 1.2 for row in train)
    # the leak a random split makes: neighbours of every test point end up in training
    shuffled = SplitArtifact.make(len(rows), method="random", seed=0)
    in_band = [f"{1.0 <= row['parameter'] <= 1.2}" for row in rows]
    both = {in_band[i] for i in shuffled.indices["train"]} & {in_band[i] for i in shuffled.indices["test"]}
    assert both == {"True", "False"}, "a random split must be seen to put the band on both sides"


def test_a_parameter_split_refuses_a_band_with_nothing_in_it():
    with pytest.raises(ValueError, match="test set would be empty"):
        parameter_split(_rows(), by="parameter", hold_out=(9.0, 10.0))


def test_a_parameter_split_refuses_a_band_that_covers_the_sweep():
    with pytest.raises(ValueError, match="nothing to train on"):
        parameter_split(_rows(), by="parameter", hold_out=(0.0, 2.0))


def test_a_parameter_split_refuses_a_categorical_key():
    with pytest.raises(TypeError, match="numeric band"):
        parameter_split(_rows(), by="fidelity", hold_out=(0.0, 1.0))


# ── 5. fidelity ─────────────────────────────────────────────────────────────────────────────────────────
def test_a_fidelity_split_trains_on_the_cheap_levels_and_never_on_the_expensive_one():
    rows = _rows()

    train, test = fidelity_split(rows, by="fidelity")

    assert {row["fidelity"] for row in test} == {"fine"}
    assert {row["fidelity"] for row in train} == {"coarse", "medium"}
    assert audit(train, test, by="fidelity") == []


def test_a_random_split_leaks_the_fidelity_levels_and_the_audit_says_so():
    rows = _rows()
    shuffled = SplitArtifact.make(len(rows), method="random", seed=0)
    train = [rows[i] for i in shuffled.indices["train"]]
    test = [rows[i] for i in shuffled.indices["test"]]

    assert audit(train, test, by="fidelity") == ["coarse", "fine", "medium"]


def test_a_fidelity_split_refuses_a_single_level_dataset():
    rows = [dict(row, fidelity="fine") for row in _rows()]

    with pytest.raises(ValueError, match="at least two levels"):
        fidelity_split(rows, by="fidelity")


# ── out-of-distribution evaluation ───────────────────────────────────────────────────────────────────────
def _artifact(hold_out: tuple[float, float] = (1.4, 1.5)) -> tuple[SplitArtifact, dict[str, np.ndarray]]:
    """The top of the sweep held out: the test rows are above every training row of the parameter."""
    rows = _rows()
    parameter = np.asarray([row["parameter"] for row in rows], dtype=np.float64)
    time = np.asarray([row["time"] for row in rows], dtype=np.float64)
    train, test = parameter_split(rows, by="parameter", hold_out=hold_out)
    indices = {"train": np.asarray([row["i"] for row in train]), "val": np.zeros(0, dtype=np.int64),
               "test": np.asarray([row["i"] for row in test])}
    artifact = SplitArtifact(indices=indices, method="parameter", seed=0, n=len(rows))
    return artifact, {"parameter": parameter, "time": time}


def test_the_held_out_band_is_reported_as_out_of_domain():
    artifact, features = _artifact()

    report = operating_domain(artifact, features)

    assert isinstance(report, DomainReport)
    assert report.part == "test"
    assert not report.in_domain
    assert "parameter" in report.outside
    # `time` is outside too: the top of a sweep is also its end, and the report saying so is the report working
    assert report.features["parameter"]["part_min"] > report.features["parameter"]["train_max"]


def test_a_band_held_out_inside_the_sweep_is_interpolation_not_extrapolation():
    """The distinction the report exists for: a band with rows on both sides is inside the training range."""
    artifact, features = _artifact(hold_out=(1.0, 1.2))

    report = operating_domain(artifact, features)

    assert report.in_domain
    assert report.features["parameter"]["n_outside"] == 0


def test_a_random_split_is_reported_inside_the_domain():
    artifact, features = _artifact()
    inside = SplitArtifact.make(60, method="random", seed=0)

    report = operating_domain(inside, features)

    assert report.in_domain, "a random split leaves training rows at both ends of the sweep, which is the point"
    assert report.worst()[1] == 0.0


def test_the_excursion_is_measured_in_training_range_widths():
    artifact, features = _artifact()
    features = dict(features)
    features["parameter"] = features["parameter"].copy()
    train_rows = np.asarray(artifact.indices["train"])
    features["parameter"][np.asarray(artifact.indices["test"])] = 100.0        # far outside
    features["parameter"][train_rows] = np.linspace(0.0, 1.0, train_rows.size)

    report = operating_domain(artifact, features)

    name, excursion = report.worst()
    assert name == "parameter"
    assert excursion == pytest.approx(99.0, rel=1e-6)     # width 1, so the excursion is the distance itself
    assert "largest excursion" in report.describe()


def test_the_margin_widens_the_domain_a_declared_one_is_wider_than_the_samples():
    artifact, features = _artifact()

    measured = operating_domain(artifact, features)
    declared = operating_domain(artifact, features, margin=0.5)

    assert declared.features["parameter"]["n_outside"] <= measured.features["parameter"]["n_outside"]


def test_a_feature_of_the_wrong_length_is_refused():
    artifact, features = _artifact()

    with pytest.raises(SplitError, match="values and the split covers"):
        operating_domain(artifact, {"short": np.zeros(3)})
