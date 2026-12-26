"""Regression tests for declared scalar-coordinate validity."""

import pytest

from pinneapple_analysis.benchmark.validity import ValidityDomain

BOX = ValidityDomain("toy", {"x": (0.0, 1.0), "y": (-1.0, 1.0)}, "synthetic")


@pytest.mark.parametrize(
    "point,coordinate",
    [
        ({}, "x"),
        ({"x": 0.5}, "y"),
        ({"y": 0.0}, "x"),
        ({"x": 1.5}, "y"),
    ],
)
def test_missing_coordinate_is_not_assessable(point, coordinate):
    assert not BOX.contains(point)
    with pytest.raises(ValueError, match=rf"coordinate '{coordinate}'"):
        BOX.distance(point)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("coordinate", ["x", "y"])
def test_nonfinite_coordinate_is_not_assessable(bad, coordinate):
    point = {"x": 0.5, "y": 0.0}
    point[coordinate] = bad
    assert not BOX.contains(point)
    with pytest.raises(ValueError, match=rf"coordinate '{coordinate}'"):
        BOX.distance(point)


@pytest.mark.parametrize(
    "point,inside,distance",
    [
        ({"x": 0.0, "y": -1.0}, True, 0.0),
        ({"x": 1.0, "y": 1.0}, True, 0.0),
        ({"x": 0.5, "y": 0.0, "extra": float("nan")}, True, 0.0),
        ({"x": 1.5, "y": -3.0}, False, 1.0),
    ],
)
def test_complete_finite_points_keep_existing_semantics(point, inside, distance):
    assert BOX.contains(point) is inside
    assert BOX.distance(point) == pytest.approx(distance)


def test_contains_keeps_existing_tolerance():
    point = {"x": 1.0 + 1e-8, "y": 0.0}
    assert not BOX.contains(point)
    assert BOX.contains(point, tol=1e-7)
