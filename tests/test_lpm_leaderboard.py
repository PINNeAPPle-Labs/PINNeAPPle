"""E6 -- the leaderboard: N models on one case, seven numbers, and a row that proves the measurement.

The row that matters most here is not a model. ``ExactChannelModel`` is the closed-form solution of the case, so its
row has to read ``1e-12`` on the error and on the residual: if it does not, the split, the sampling grid or the
residual is wrong, and every other number in the table is a fact about the harness rather than about a model.

The rest holds the three things this table exists to say: that the baselines are in it (constant, POD, nearest
neighbour), that the seven columns are measured rather than supplied, and that a residual can disagree with an error --
which is the whole reason both are columns.
"""
from __future__ import annotations

import numpy as np
import pytest

from benchmarks.lpm_leaderboard import (
    ConstantModel,
    ExactChannelModel,
    KNNModel,
    MLPModel,
    PODModel,
    RidgeModel,
    channel_case,
    leaderboard,
    measure,
)


@pytest.fixture(scope="module")
def case():
    return channel_case(n=48, seed=1, n_points=16)


@pytest.fixture(scope="module")
def board(case):
    candidates = [ExactChannelModel(n_points=16), ConstantModel(), KNNModel(), RidgeModel(), PODModel(rank=1),
                  MLPModel(hidden=16, epochs=40, seed=0)]
    return {row.name: row for row in (measure(candidate, case) for candidate in candidates)}


def test_the_analytic_solution_is_reproduced_exactly(board):
    row = board["analytic"]
    assert row.relative_l2 < 1e-12, "the harness cannot even score the solution it was handed"
    assert row.physics_residual < 1e-9, "the residual of the exact solution must vanish"


def test_every_row_carries_the_seven_numbers(case):
    row = measure(ConstantModel(), case)
    record = row.as_row()
    for column in ("relative_l2", "generalization_gap", "peak_memory_mb", "train_seconds", "latency_ms", "speedup",
                   "physics_residual"):
        assert column in record, f"the table promises '{column}'"
    assert record["relative_l2"] > 0 and record["latency_ms"] > 0 and record["peak_memory_mb"] >= 0


def test_the_constant_field_is_the_floor(board, case):
    assert board["constant"].relative_l2 > case.tolerance, "a baseline inside the tolerance measures nothing"
    assert board["constant"].relative_l2 == max(row.relative_l2 for row in board.values())


def test_the_baselines_that_use_the_parameter_beat_the_one_that_does_not(board):
    assert board["pod-1"].relative_l2 < board["constant"].relative_l2
    assert board["ridge"].relative_l2 < board["constant"].relative_l2
    assert board["knn-1"].relative_l2 < board["constant"].relative_l2


def test_on_a_rank_one_family_pod_and_ridge_coincide_and_that_is_the_finding(board):
    """The field family is one shape scaled: a POD of it spans the same subspace as the linear map, so a campaign that
    reads "POD beats the constant field" has learned about the parameter, not about a representation."""
    assert abs(board["pod-1"].relative_l2 - board["ridge"].relative_l2) < 1e-8, (
        "the same subspace reached through an SVD and through the parameters agrees to floating point, not bitwise")


def test_the_residual_sees_what_the_error_hides(board):
    mlp = board["mlp-16"]
    assert mlp.relative_l2 < board["pod-1"].relative_l2, "the network fits the samples better than the linear map"
    assert mlp.physics_residual > 100 * board["analytic"].physics_residual, (
        "a data fit that is accurate and does not satisfy the equation is the case the residual column exists for")


def test_the_table_is_sorted_by_error_and_the_names_are_the_ones_in_it(board):
    records, table = leaderboard(list(board.values()))
    errors = [row["relative_l2"] for row in records]
    assert errors == sorted(errors)
    assert len(set(row["name"] for row in records)) == len(records), "two rows with one name is not a comparison"
    assert table.count("\n|") == len(records) + 1, "one markdown line per model, plus the header"


def test_the_measurement_is_repeatable(case):
    assert measure(RidgeModel(), case).relative_l2 == measure(RidgeModel(), case).relative_l2
