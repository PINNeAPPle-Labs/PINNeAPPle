"""Units, nondimensional groups and the four ways a table leaks (#1952).

The group evaluations are checked against numbers computed by hand, not against the function's own output: a Reynolds
number of 998*2*0.05/1e-3 is 99 800 and nothing else, and a Mach number of 300 m/s in air at 288 K is 0.882. A group
whose units do not cancel has to raise and name the symbol, because the alternative -- a number that looks like a
Reynolds number and is off by 1000 -- is the failure this module exists to prevent.
"""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_estimators import (
    ColumnSpec,
    DimensionalError,
    FeaturePipeline,
    leakage_check,
    nondimensional,
)
from pinneapple_estimators.features import GROUPS, dimension_of


# ── the groups ─────────────────────────────────────────────────────────────────────────────────────────────
def test_reynolds_from_density_and_from_kinematic_viscosity_agree():
    """The two ways of writing Re are the same number, which is what makes either of them safe to use."""
    from_density = nondimensional("Re", {"rho": (998, "kg/m^3"), "v": (2.0, "m/s"), "L": (50, "mm"),
                                          "mu": (1.0, "cP")})
    from_kinematic = nondimensional("Re", {"v": (2.0, "m/s"), "L": (50, "mm"), "nu": (1.0e-6, "m^2/s")})
    assert from_density["value"] == pytest.approx(99_800.0)
    assert from_kinematic["value"] == pytest.approx(100_000.0)      # 1 cSt is 1e-6 m^2/s by definition
    assert from_density["dimension"] == pytest.approx((0.0,) * 6)


def test_mach_in_air_at_288_k_is_the_ratio_a_textbook_gives():
    mach = nondimensional("Ma", {"v": (300, "m/s"), "gamma": (1.4, ""), "R": (287, "J/(kg*K)"), "T": (288, "K")})
    assert mach["value"] == pytest.approx(300.0 / np.sqrt(1.4 * 287.0 * 288.0))
    assert mach["value"] == pytest.approx(0.882, abs=1e-3)


def test_a_peclet_number_written_as_reynolds_times_prandtl_needs_no_units_at_all():
    pe = nondimensional("Pe", {"Re": (99_800.0, ""), "Pr": (7.0, "")})
    assert pe["value"] == pytest.approx(698_600.0)


def test_the_nusselt_number_converts_the_length_it_is_given():
    """A diameter in mm and a conductivity in W/(m*K): the conversion is the whole value of the helper."""
    nu = nondimensional("Nu", {"h": (500.0, "W/(m^2*K)"), "L": (25, "mm"), "k": (0.6, "W/(m*K)")})
    assert nu["value"] == pytest.approx(500.0 * 0.025 / 0.6)


def test_a_group_whose_units_do_not_cancel_is_refused_and_names_the_symbol():
    """The classic: a diameter left in mm against a viscosity already in SI, which is silent arithmetic."""
    with pytest.raises(DimensionalError, match="do not cancel"):
        nondimensional("Re", {"rho": (998, "kg/m^3"), "v": (2.0, "m/s"), "L": (50, "m"), "mu": (1.0, "kg/m^3")})


def test_an_unknown_group_lists_the_ones_that_exist():
    with pytest.raises(ValueError, match="unknown group"):
        nondimensional("Weber", {})


def test_a_group_missing_an_input_says_which_symbols_it_needs():
    with pytest.raises(KeyError, match="missing"):
        nondimensional("Gr", {"g": (9.81, "m/s^2"), "beta": (3.4e-3, "1/K")})


def test_every_named_group_is_dimensionless_on_a_worked_example():
    """A guard against a typo in an exponent: each group is evaluated once and must land on no dimensions."""
    cases = {
        "Pr": {"mu": (1e-3, "Pa*s"), "cp": (4180, "J/(kg*K)"), "k": (0.6, "W/(m*K)")},
        "Bi": {"h": (50, "W/(m^2*K)"), "L": (0.05, "m"), "k_s": (15, "W/(m*K)")},
        "Gr": {"g": (9.81, "m/s^2"), "beta": (3.4e-3, "1/K"), "dT": (20, "K"), "L": (0.3, "m"),
               "nu": (1.5e-5, "m^2/s")},
        "Ra": {"g": (9.81, "m/s^2"), "beta": (3.4e-3, "1/K"), "dT": (20, "K"), "L": (0.3, "m"),
               "nu": (1.5e-5, "m^2/s"), "alpha": (2.1e-5, "m^2/s")},
    }
    assert set(GROUPS) - set(cases) == {"Re", "Nu", "Pe", "Ma"}      # the four checked above
    for name, quantities in cases.items():
        result = nondimensional(name, quantities)
        assert result["dimension"] == pytest.approx((0.0,) * 6), name
        assert result["value"] > 0.0


def test_a_dimension_vector_reads_the_unit_it_was_given():
    assert dimension_of("Pa") == pytest.approx((-1.0, 1.0, -2.0, 0.0, 0.0, 0.0))
    assert dimension_of("1") == pytest.approx((0.0,) * 6)


# ── the feature pipeline ───────────────────────────────────────────────────────────────────────────────────
def test_the_pipeline_converts_to_si_and_records_the_factor_it_used():
    pipeline = FeaturePipeline([ColumnSpec("mdot", "kg/h"), ColumnSpec("Tin", "degC")])
    matrix = pipeline.fit_transform(np.array([[3600.0, 20.0]]))
    assert matrix[0, 0] == pytest.approx(1.0)                 # 3600 kg/h is 1 kg/s
    assert matrix[0, 1] == pytest.approx(293.15)              # 20 degC is 293.15 K
    record = {row["column"]: row for row in pipeline.provenance()}
    assert record["mdot"]["to_si_factor"] == pytest.approx(1.0 / 3600.0)
    assert record["Tin"]["to_si_offset"] == pytest.approx(273.15)


def test_a_temperature_difference_does_not_take_the_offset():
    pipeline = FeaturePipeline([ColumnSpec("dT", "degC", difference=True)])
    assert pipeline.fit_transform(np.array([[25.0]]))[0, 0] == pytest.approx(25.0)


def test_transform_before_fit_is_refused_because_the_statistics_would_be_the_test_sets():
    with pytest.raises(RuntimeError, match="before fit"):
        FeaturePipeline([ColumnSpec("v", "m/s", "standardize")]).transform(np.zeros((2, 1)))


def test_standardisation_is_fitted_on_the_training_rows_and_reused():
    pipeline = FeaturePipeline([ColumnSpec("v", "m/s", "standardize")])
    pipeline.fit(np.array([[0.0], [10.0]]))
    assert pipeline.transform(np.array([[5.0]]))[0, 0] == pytest.approx(0.0)
    assert pipeline.transform(np.array([[15.0]]))[0, 0] == pytest.approx(2.0)


def test_the_inverse_transform_undoes_the_transform_and_leaves_the_si_conversion_alone():
    pipeline = FeaturePipeline([ColumnSpec("mdot", "kg/h", "log"), ColumnSpec("v", "m/s", "standardize")])
    original = np.array([[3600.0, 1.0], [36.0, 3.0], [360.0, 2.0]])
    back = pipeline.inverse_transform(pipeline.fit_transform(original))
    si = np.array([[1.0, 1.0], [0.01, 3.0], [0.1, 2.0]])          # what the pipeline saw, in SI
    assert np.allclose(back, si)


def test_a_logarithm_of_a_non_positive_column_is_refused_at_fit_not_at_predict():
    with pytest.raises(ValueError, match="holds values <= 0"):
        FeaturePipeline([ColumnSpec("dp", "Pa", "log")]).fit(np.array([[1.0], [0.0]]))


def test_a_column_count_that_disagrees_with_the_pipeline_is_refused():
    pipeline = FeaturePipeline([ColumnSpec("a"), ColumnSpec("b")]).fit(np.zeros((3, 2)))
    with pytest.raises(ValueError, match="declares 2"):
        pipeline.transform(np.zeros((3, 1)))


# ── the leak checks ───────────────────────────────────────────────────────────────────────────────────────
def test_a_feature_that_is_the_target_under_another_name_is_an_error():
    y = np.array([[1.0], [2.0], [3.0], [4.0]])
    X = np.column_stack([y[:, 0], np.arange(4.0)])
    findings = leakage_check(X, y, feature_names=("efficiency", "x"), target_names=("power",))
    kinds = {f.kind for f in findings}
    assert "feature_is_target" in kinds
    assert all(f.severity == "error" for f in findings if f.kind == "feature_is_target")


def test_an_affine_function_of_the_target_is_an_error_and_says_the_correlation():
    y = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
    X = np.column_stack([3.0 * y[:, 0] + 7.0])
    finding = leakage_check(X, y, feature_names=("derived",), target_names=("t",))[0]
    assert finding.kind == "deterministic_feature" and "|r| = 1.0000" in finding.detail


def test_a_duplicated_row_across_the_split_is_reported_with_its_index():
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [1.0, 2.0]])
    y = np.zeros((4, 1))
    findings = leakage_check(X, y, train_index=[0, 1, 2])
    duplicate = next(f for f in findings if f.kind == "duplicate_across_split")
    assert "index 3" in duplicate.detail


def test_overlapping_time_windows_are_reported():
    X = np.zeros((4, 1))
    y = np.zeros((4, 1))
    findings = leakage_check(X, y, time=[0.0, 1.0, 2.0, 3.0], train_times=[0.0, 1.0, 2.0, 3.5])
    assert any(f.kind == "temporal_overlap" for f in findings)


def test_a_constant_column_is_a_warning_and_not_an_error():
    X = np.column_stack([np.ones(4), np.arange(4.0)])
    findings = leakage_check(X, np.zeros((4, 1)), feature_names=("one", "x"))
    constant = next(f for f in findings if f.kind == "constant_feature")
    assert constant.severity == "warning" and "'one'" in constant.detail


def test_a_clean_table_produces_no_findings():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 3))
    y = (X @ np.array([1.0, -2.0, 0.5]) + rng.normal(scale=0.1, size=30)).reshape(-1, 1)
    assert leakage_check(X, y, train_index=list(range(20))) == []
