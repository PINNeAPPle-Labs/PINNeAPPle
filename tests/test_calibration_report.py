"""Coverage and width reported together, because either one alone can be made to look good."""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_analysis.uncertainty.calibration_report import (
    LEVELS,
    CalibrationReport,
    LevelReport,
    compare,
    report,
)
from pinneapple_analysis.uncertainty.recalibration import VarianceScaling


def _honest(n=2000, seed=0):
    """A mean that is right and a width of one: the model this report should call calibrated."""
    rng = np.random.default_rng(seed)
    mean = rng.normal(size=n)
    return mean, mean + rng.normal(size=n), np.ones(n)


def _overconfident(n=500, seed=0):
    """The same model with a width that is half what it should be."""
    mean, y, _ = _honest(n, seed)
    return mean, y, np.ones(n) * 0.5


# -- the report --------------------------------------------------------------
def test_an_honest_model_reports_the_coverage_it_claims():
    mean, y, std = _honest()
    result = report(mean, y, std)
    assert result.coverage_at(0.95) == pytest.approx(0.95, abs=0.02)
    assert result.coverage_at(0.5) == pytest.approx(0.5, abs=0.03)


def test_an_honest_model_is_calibrated_by_both_numbers():
    assert report(*_honest()).calibrated is True


def test_an_overconfident_model_is_not_calibrated():
    result = report(*_overconfident())
    assert result.calibrated is False
    assert result.coverage_at(0.95) < 0.8


def test_the_width_is_reported_beside_the_coverage():
    result = report(*_honest())
    assert result.width_at(0.95) == pytest.approx(2 * 1.959963984540054, rel=1e-6)
    assert result.width_at(0.5) < result.width_at(0.95)


def test_the_default_levels_are_the_ones_the_module_documents():
    assert LEVELS == (0.5, 0.8, 0.9, 0.95)
    assert [row.level for row in report(*_honest()).levels] == list(LEVELS)


def test_a_level_outside_the_unit_interval_is_refused():
    mean, y, std = _honest(100)
    with pytest.raises(ValueError, match="must be in"):
        report(mean, y, std, levels=(0.0, 0.95))


def test_a_report_with_no_level_is_refused():
    mean, y, std = _honest(100)
    with pytest.raises(ValueError, match="at least one level"):
        report(mean, y, std, levels=())


def test_arrays_of_different_length_are_refused():
    with pytest.raises(ValueError, match="same length"):
        report(np.zeros(3), np.zeros(4), np.ones(3))


def test_an_empty_report_is_refused():
    with pytest.raises(ValueError, match="at least one case"):
        report(np.zeros(0), np.zeros(0), np.zeros(0))


def test_a_negative_width_is_refused():
    with pytest.raises(ValueError, match="cannot be negative"):
        report(np.zeros(3), np.zeros(3), -np.ones(3))


def test_a_non_finite_case_is_refused_rather_than_silently_dropped():
    mean, y, std = _honest(50)
    mean[0] = np.nan
    with pytest.raises(ValueError, match="not finite"):
        report(mean, y, std)


def test_asking_for_a_level_the_report_does_not_have_says_which_it_has():
    result = report(*_honest(100))
    with pytest.raises(KeyError, match="0.99"):
        result.coverage_at(0.99)


# -- the admission rule ------------------------------------------------------
def test_the_level_is_admitted_when_it_lies_inside_the_binomial_interval():
    # a measured coverage of exactly the level always has a one-sided lower bound below it, so the
    # admission has to be a two-sided statement or the 95% level would be unreachable in principle
    row = next(r for r in report(*_honest()).levels if r.level == 0.95)
    assert row.lower_bound < row.coverage < row.upper_bound
    assert row.admitted is True


def test_a_small_sample_is_not_admitted_on_a_point_estimate_alone():
    mean, y, std = _honest(60)
    result = report(mean, y, std)
    row = next(r for r in result.levels if r.level == 0.95)
    assert row.lower_bound < row.upper_bound
    assert row.cases == 60


def test_a_level_reports_its_gap_from_the_claim():
    row = LevelReport(level=0.95, coverage=0.70, mean_width=1.0, cases=100, lower_bound=0.6, upper_bound=0.78)
    assert row.gap == pytest.approx(-0.25)
    assert row.admitted is False


def test_a_level_describes_itself_with_both_numbers():
    row = LevelReport(level=0.95, coverage=0.95, mean_width=2.0, cases=100, lower_bound=0.90, upper_bound=0.98)
    text = row.describe()
    assert "95%" in text and "coverage 0.950" in text and "mean width 2" in text and "admitted" in text


# -- before and after a recalibration ---------------------------------------
def test_a_recalibration_raises_coverage_and_the_comparison_shows_the_width_it_cost():
    mean, y, std = _overconfident()
    before = report(mean, y, std)
    calibrator = VarianceScaling().fit(mean, y, std)
    mean_after, std_after = calibrator.apply(mean, std)
    after = report(mean_after, y, std_after)

    assert before.calibrated is False
    assert after.calibrated is True

    comparison = compare(before, after)
    assert comparison["improved"] is True
    assert comparison["width_grew"] is True
    assert comparison["rows"][-1]["width_ratio"] == pytest.approx(calibrator.factor, rel=1e-6)
    assert comparison["ece_after"] < comparison["ece_before"]


def test_comparing_reports_over_different_levels_is_refused():
    before = report(*_honest(200))
    after = report(*_honest(200), levels=(0.5, 0.9))
    with pytest.raises(ValueError, match="same levels"):
        compare(before, after)


def test_a_comparison_that_bought_nothing_is_reported_as_such():
    honest = report(*_honest())
    comparison = compare(honest, honest)
    assert comparison["improved"] is False
    assert comparison["width_grew"] is False


# -- the namespace -----------------------------------------------------------
def test_the_uncertainty_namespace_reaches_the_report():
    import pinneapple as pp

    assert pp.uncertainty.CalibrationReport is CalibrationReport
    assert pp.uncertainty.compare is compare
    result = pp.uncertainty.report(*_honest(200))
    assert result.cases == 200
    assert "coverage" in result.describe()
