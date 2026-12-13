"""The uncertainty budget, checked against the GUM's own arithmetic and against scipy where it exists.

The reference for the combination rule is the GUM itself (JCGM 100:2008, 5.1.2): independent
contributions combine as the root sum of squares of their sensitivity-weighted standard uncertainties.
The reference for the coverage factor is 6.3.3 and G.3-G.4: the normal quantile when the degrees of
freedom are large, Student's t when they are small. Both are checked against values that do not come
from this module — a hand-computed 3-4-5 triangle for the combination, and scipy's distribution
functions for the quantiles where scipy is installed.
"""
from __future__ import annotations

import math

import pytest

from pinneapple_analysis.uncertainty.gum import (
    Contribution,
    budget,
    combined,
    coverage_factor,
    expanded,
)

# --------------------------------------------------------------------------- the combination rule


def test_independent_contributions_combine_as_the_root_sum_of_squares():
    """3 and 4 give 5: an arithmetic fact, not a tolerance."""
    assert combined([("a", 3.0), ("b", 4.0)]) == pytest.approx(5.0)


def test_the_sensitivity_coefficient_weights_the_contribution():
    assert combined([("a", 2.0, 3.0)]) == pytest.approx(6.0)


def test_a_single_contribution_is_its_own_combined_uncertainty():
    assert combined([("a", 1.7)]) == pytest.approx(1.7)


def test_an_empty_budget_has_no_uncertainty():
    assert combined([]) == 0.0


def test_a_correlated_budget_is_refused_rather_than_understated():
    """Dropping the covariance terms makes u_c smaller than the truth, which is the wrong direction."""
    with pytest.raises(ValueError, match="covariance"):
        combined([("a", 1.0)], correlated=True)


def test_a_contribution_can_be_a_dataclass_or_a_tuple():
    same = combined([Contribution("a", 3.0), Contribution("b", 4.0)])
    assert same == pytest.approx(combined([("a", 3.0), ("b", 4.0)]))


def test_something_that_is_neither_is_refused():
    with pytest.raises(TypeError):
        combined([42])


# --------------------------------------------------------------------------- the coverage factor


def test_the_normal_factor_for_95_percent_is_1_96():
    assert coverage_factor(0.95) == pytest.approx(1.9600, abs=1e-4)


def test_the_normal_factor_for_99_percent_is_2_58():
    assert coverage_factor(0.99) == pytest.approx(2.5758, abs=1e-4)


def test_an_unlisted_confidence_is_computed_not_interpolated():
    k = coverage_factor(0.975)
    assert k == pytest.approx(2.2414, abs=1e-3)


@pytest.mark.parametrize("confidence", [0.90, 0.95, 0.99, 0.975])
def test_the_normal_quantile_matches_scipy(confidence):
    scipy_stats = pytest.importorskip("scipy.stats")
    expected = scipy_stats.norm.ppf(0.5 + confidence / 2.0)
    assert coverage_factor(confidence) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("dof", [1, 2, 5, 10, 20])
def test_the_student_factor_matches_scipy_for_small_degrees_of_freedom(dof):
    """GUM G.3: with few degrees of freedom the factor is larger than the normal one, and by how much
    is a property of the t distribution, not a rule of thumb."""
    scipy_stats = pytest.importorskip("scipy.stats")
    expected = scipy_stats.t.ppf(0.975, dof)
    assert coverage_factor(0.95, dof=dof) == pytest.approx(expected, rel=1e-6)


def test_few_degrees_of_freedom_widen_the_interval():
    assert coverage_factor(0.95, dof=3) > coverage_factor(0.95)


def test_many_degrees_of_freedom_converge_on_the_normal_factor():
    assert coverage_factor(0.95, dof=100) == pytest.approx(coverage_factor(0.95), rel=1e-3)


def test_a_confidence_outside_the_open_interval_is_refused():
    for bad in (0.0, 1.0, -0.5, 1.5):
        with pytest.raises(ValueError):
            coverage_factor(bad)


# --------------------------------------------------------------------------- the expanded uncertainty


def test_the_expanded_uncertainty_is_k_times_uc():
    result = expanded(2.0, confidence=0.95)
    assert result["U"] == pytest.approx(2.0 * result["k"])
    assert result["confidence"] == 0.95


def test_the_expanded_uncertainty_carries_the_factor_it_used():
    """A number quoted without its k cannot be compared with another lab's."""
    result = expanded(1.0, confidence=0.99)
    assert result["k"] == pytest.approx(2.5758, abs=1e-4)


# --------------------------------------------------------------------------- the budget table


def test_the_budget_shares_sum_to_one():
    table = budget([("resolution", 0.5), ("calibration", 1.2), ("repeatability", 0.8)])
    assert sum(row["share"] for row in table["components"]) == pytest.approx(1.0)


def test_the_budget_is_ordered_by_contribution():
    """The first row is the one worth attacking; a table in input order hides that."""
    table = budget([("small", 0.1), ("large", 2.0), ("medium", 0.5)])
    assert [row["source"] for row in table["components"]] == ["large", "medium", "small"]


def test_the_budget_reports_uc_and_U_together():
    table = budget([("a", 3.0), ("b", 4.0)], confidence=0.95)
    assert table["uc"] == pytest.approx(5.0)
    assert table["U"] == pytest.approx(5.0 * 1.96, abs=1e-3)


def test_a_zero_budget_does_not_divide_by_zero():
    table = budget([("nothing", 0.0)])
    assert table["uc"] == 0.0
    assert table["components"][0]["share"] == 0.0


def test_the_sensitivity_appears_in_the_table():
    table = budget([("a", 2.0, 3.0)])
    row = table["components"][0]
    assert row["sensitivity"] == 3.0
    assert row["weighted"] == pytest.approx(6.0)
    assert math.isclose(table["uc"], 6.0)
