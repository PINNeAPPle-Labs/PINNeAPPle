"""Finite wall-clock limit validation, independent of any model."""

import math

import pytest

from pinneapple_analysis.cost.equal_budget import ComputeBudget
from pinneapple_core.errors import BadValue


@pytest.mark.parametrize("wall_s", [math.nan, math.inf])
@pytest.mark.parametrize("steps", [None, 4])
def test_nonfinite_wall_limit_is_refused_even_with_another_limit(wall_s, steps):
    with pytest.raises(BadValue, match="wall_s"):
        ComputeBudget(wall_s=wall_s, steps=steps)


@pytest.mark.parametrize("wall_s", [0.0, -1.0, -math.inf])
def test_nonpositive_wall_limit_remains_refused(wall_s):
    with pytest.raises(BadValue, match="wall_s"):
        ComputeBudget(wall_s=wall_s)


@pytest.mark.parametrize("factor", [math.nan, math.inf])
def test_scaling_cannot_produce_nonfinite_wall_limit(factor):
    with pytest.raises(BadValue, match="wall_s"):
        ComputeBudget(wall_s=2.0).scaled(factor)


def test_valid_wall_limit_fraction_scaling_and_other_limits_are_preserved():
    budget = ComputeBudget(wall_s=2.0, steps=4)
    assert budget.fraction(1.0, 0.0, 1) == 0.5
    assert budget.scaled(0.5).to_dict() == {"wall_s": 1.0, "flops": None, "steps": 2}
    assert ComputeBudget(steps=4).fraction(100.0, 0.0, 2) == 0.5
    assert ComputeBudget(flops=10.0).wall_s is None
