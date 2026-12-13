"""What each architecture costs, measured on the instance the probe builds."""
from __future__ import annotations

from pinneapple_neural.architectures.capabilities import capabilities
from pinneapple_neural.architectures.costs import (
    BYTES,
    TRAINING_COPIES,
    measure,
    summary,
    table,
)


# -- one architecture --------------------------------------------------------
def test_a_measurable_architecture_reports_its_parameter_count():
    row = measure("fno2d")
    assert row["measured"] is True
    assert row["parameters"] > 0
    assert row["input_kind"] == "grid_2d"


def test_the_memory_figures_follow_from_the_parameter_count():
    row = measure("fno2d")
    assert row["bytes_inference"] == row["parameters"] * BYTES
    assert row["bytes_training"] == row["parameters"] * BYTES * TRAINING_COPIES


def test_the_training_footprint_is_the_four_copies_a_step_holds():
    assert TRAINING_COPIES == 4, "weights, gradients and two Adam moments"
    assert BYTES == 4


def test_the_build_and_forward_times_are_measured_not_estimated():
    row = measure("fno2d")
    assert row["seconds_build"] >= 0.0
    assert row["seconds_forward"] is not None
    assert row["seconds_forward"] >= 0.0


def test_an_unregistered_name_is_reported_with_a_reason_and_no_numbers():
    row = measure("no_such_architecture")
    assert row["measured"] is False
    assert row["reason"]
    assert "parameters" not in row


def test_an_architecture_that_cannot_be_built_is_reported_with_the_reason():
    # the dominant gap: a constructor the registry does not standardise, so a generic build cannot reach it
    row = measure("autoformer")
    assert row["measured"] is False
    assert "TypeError" in row["reason"] and "required" in row["reason"]
    assert "parameters" not in row, "a guessed parameter count is worse than a hole"


def test_a_lazy_model_is_counted_after_its_forward_pass_rather_than_raising():
    # a LazyModule has UninitializedParameter until it runs; counting before that raises
    lazy = [name for name, cap in capabilities().items() if cap.input_kind == "pointwise_coords"]
    measured = [measure(name) for name in lazy[:5]]
    assert all(row["measured"] for row in measured), [row for row in measured if not row["measured"]]


# -- the table ---------------------------------------------------------------
def test_the_table_covers_every_registered_architecture():
    rows = table()
    assert {row["name"] for row in rows} == set(capabilities())


def test_the_table_puts_the_measured_first_and_sorts_them_by_size():
    rows = table()
    measured = [row for row in rows if row["measured"]]
    unmeasured = [row for row in rows if not row["measured"]]
    assert rows[: len(measured)] == measured, "an unmeasured row must not sort among the measured ones"
    assert rows[len(measured):] == unmeasured
    sizes = [row["parameters"] for row in measured]
    assert sizes == sorted(sizes)


def test_every_measured_row_carries_every_number():
    for row in table():
        if not row["measured"]:
            assert row["reason"], f"{row['name']} is unmeasured with no reason"
            continue
        for key in ("parameters", "bytes_inference", "bytes_training", "seconds_build", "input_kind"):
            assert key in row, f"{row['name']} is missing {key}"


def test_the_summary_accounts_for_every_architecture():
    counts = summary()
    assert counts["registered"] == len(capabilities())
    assert counts["measured"] + counts["unmeasured"] == counts["registered"]


def test_the_summary_names_the_largest_and_the_smallest():
    counts = summary()
    rows = {row["name"]: row for row in table() if row["measured"]}
    assert rows[counts["largest"]]["parameters"] == counts["parameters_max"]
    assert rows[counts["smallest"]]["parameters"] == counts["parameters_min"]


def test_the_summary_reports_a_real_span():
    counts = summary()
    assert counts["parameters_max"] > counts["parameters_min"]


# -- the namespace -----------------------------------------------------------
def test_the_models_namespace_reaches_the_cost_table():
    import pinneapple as pp

    assert pp.models.cost("fno2d")["measured"] is True
    assert len(pp.models.costs()) == len(capabilities())
    assert pp.models.cost_summary()["registered"] == len(capabilities())


def test_the_cost_measurement_uses_the_same_instance_the_probe_does():
    from pinneapple_neural.surrogate_interface import probe, synthetic

    settings = synthetic("fno2d")
    assert settings is not None
    representation, kwargs, _batch = settings
    assert representation.geometry == "structured_grid"
    assert "in_channels" in kwargs
    assert probe("fno2d")["forward"] is True
