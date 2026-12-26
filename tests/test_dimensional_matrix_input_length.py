"""Regression tests for malformed Buckingham Pi exponent vectors (#4024)."""

from fractions import Fraction

from pinneapple_analysis.dynamics.dimensional import DimensionalMatrix, PhysicalQuantity


def test_dimensional_matrix_rejects_wrong_length_exponents():
    matrix = DimensionalMatrix(
        [
            PhysicalQuantity.of("x", L=1),
            PhysicalQuantity.of("y", L=1),
            PhysicalQuantity.of("t", T=1),
        ]
    )

    for alpha in ([], [0], [1, -1], [1, -1, 0, 999]):
        assert not matrix.is_dimensionless(alpha), alpha

    assert matrix.is_dimensionless([0, 0, 0])
    assert matrix.is_dimensionless([Fraction(1, 2), Fraction(-1, 2), 0])
    assert not matrix.is_dimensionless([1, -1, 1])
    assert all(matrix.is_dimensionless(alpha) for alpha in matrix.nullspace())


def test_dimensionless_matrix_still_requires_one_exponent_per_quantity():
    matrix = DimensionalMatrix([PhysicalQuantity.of("x"), PhysicalQuantity.of("y")])

    assert matrix.array().shape == (0, 2)
    for alpha in ([], [1], [1, 2, 3]):
        assert not matrix.is_dimensionless(alpha), alpha

    assert matrix.is_dimensionless([1, 2])
    assert all(matrix.is_dimensionless(alpha) for alpha in matrix.nullspace())
