"""A discovered equation is checked against held-out data and against its own dimensions."""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_analysis.inverse_problems.discovery import (
    Term,
    dimensional_check,
    equation_string,
    pde_find,
    sindy,
)

T = np.linspace(0.0, 4.0, 240)
U = 3.0 * np.exp(-1.2 * T)                 # du/dt = -1.2 u, u in m, t in s, so the term is [m s^-1]
DU = -1.2 * U
DIM = {"m": 1, "s": -1}


def test_a_known_decay_is_recovered_and_predicts_the_held_out_part():
    eq = sindy([Term("u", U, DIM)], DU, target_dimensions=DIM)
    assert eq.coefficients[0] == pytest.approx(-1.2, abs=1e-2)
    assert eq.equation() == "du/dt = -1.2 u"
    assert eq.train_residual < 1e-3 and eq.holdout_residual < 1e-3
    assert eq.generalises is True
    assert eq.dimensionally_consistent
    assert eq.n_train + eq.n_holdout == T.size and eq.n_holdout > 0


def test_the_held_out_points_are_the_ones_the_fit_never_saw():
    """The split is chronological, so the held-out index range is known and the residual can be recomputed."""
    u = U
    eq = sindy([Term("u", u, DIM)], DU, target_dimensions=DIM, holdout=0.25)
    cut = len(u) - eq.n_holdout
    assert np.array_equal(np.arange(len(u) - eq.n_holdout, len(u)), np.arange(cut, len(u)))
    by_hand = float(np.sqrt(np.mean((DU[cut:] - eq.coefficients[0] * u[cut:]) ** 2)))
    assert eq.holdout_residual == pytest.approx(by_hand, rel=1e-12)
    assert eq.train_residual == pytest.approx(
        float(np.sqrt(np.mean((DU[:cut] - eq.coefficients[0] * u[:cut]) ** 2))), rel=1e-12)


def test_a_term_whose_dimensions_cannot_add_up_is_reported_whatever_the_fit_likes():
    eq = sindy([Term("u", U, DIM), Term("u^2", U ** 2, {"m": 2, "s": -1})], DU, target_dimensions=DIM)
    assert len(eq.active) == 2                   # the regression kept it
    assert not eq.dimensionally_consistent
    assert any("'u^2'" in why and "m^2 s^-1" in why for why in eq.dimension_problems)
    assert eq.to_dict()["dimensionally_consistent"] is False


def test_dimensions_are_checked_only_on_the_terms_that_survived():
    """A wrong-dimension candidate that the threshold removes is not a problem -- that is why the check means something."""
    kept = dimensional_check([Term("u", U, DIM)], DIM)
    assert kept == []
    bad = dimensional_check([Term("u", U, DIM), Term("v", U, {"m": 1})], DIM)
    assert len(bad) == 1 and "'v'" in bad[0]


def test_without_declared_dimensions_the_check_says_it_was_not_run():
    eq = sindy([Term("u", U, DIM)], DU)
    assert not eq.dimensionally_consistent
    assert "NOT checked" in eq.dimension_problems[0]


def test_an_equation_that_stops_being_true_does_not_generalise():
    """The relation changes half way; a chronological split puts the change in the held-out part, and it shows."""
    changed = np.concatenate([DU[:120], -DU[120:]])
    eq = sindy([Term("u", U, DIM)], changed, target_dimensions=DIM, holdout=0.5)
    assert eq.train_residual < 1e-3
    # the second half is the opposite equation: the held-out error is thousands of times the fitted one,
    # and it is the ratio that says so -- in absolute terms the second half is simply a small signal
    assert eq.holdout_residual > 100.0 * eq.train_residual
    assert eq.generalises is False
    assert eq.to_dict()["generalises"] is False


def test_pde_find_is_the_same_regression_with_the_derivatives_in_the_library():
    x = np.linspace(0, 1, 240)
    rng = np.random.default_rng(0)
    u = np.sin(np.pi * x) + 0.4 * np.sin(2 * np.pi * x)
    u_x = np.pi * np.cos(np.pi * x) + 0.8 * np.pi * np.cos(2 * np.pi * x)
    u_xx = -(np.pi ** 2) * np.sin(np.pi * x) - 1.6 * np.pi ** 2 * np.sin(2 * np.pi * x)
    # the target the data actually follows, with the noise any derivative estimate carries
    target = 0.1 * u_xx + 1e-4 * rng.normal(size=x.size)
    eq = pde_find([Term("u", u, DIM)], [Term("u_x", u_x, DIM), Term("u_xx", u_xx, DIM)], target,
                  target_dimensions=DIM)
    assert "u_xx" in eq.names and eq.coefficients[eq.names.index("u_xx")] == pytest.approx(0.1, abs=1e-3)
    assert eq.dimensionally_consistent and eq.generalises is True
    with pytest.raises(ValueError, match="spatial derivative terms"):
        pde_find([Term("u", u, DIM)], [], target, target_dimensions=DIM)


def test_a_term_sampled_differently_from_the_target_is_refused():
    with pytest.raises(ValueError, match="samples, the target has"):
        sindy([Term("u", U[:-1], DIM)], DU, target_dimensions=DIM)


def test_the_equation_string_lists_only_what_survived():
    text = equation_string(np.array([-1.2, 0.0, 2.0]), ["u", "u^2", "sin(t)"], target="du/dt")
    assert text == "du/dt = -1.2 u +2 sin(t)"
    assert equation_string(np.zeros(2), ["a", "b"]) == "du/dt = 0"


def test_the_holdout_fraction_is_validated():
    with pytest.raises(ValueError, match="holdout must be"):
        sindy([Term("u", U, DIM)], DU, target_dimensions=DIM, holdout=1.5)
    with pytest.raises(ValueError, match="cannot be split"):
        sindy([Term("u", U[:3], DIM)], DU[:3], target_dimensions=DIM, holdout=0.6)


def test_no_holdout_is_recorded_as_none_not_as_true():
    eq = sindy([Term("u", U, DIM)], DU, target_dimensions=DIM, holdout=0.0)
    assert eq.holdout_residual is None and eq.generalises is None
    assert eq.n_holdout == 0 and eq.n_train == T.size
