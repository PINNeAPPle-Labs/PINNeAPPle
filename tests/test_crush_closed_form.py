"""The Abramowicz-Jones mean crush force and the curve around it (#692).

The reference is the paper's own expression, and every number here is derived from it in the test rather than
copied from a table: the two published forms are checked against each other, the exponents are checked by scaling,
and the units are checked by asking the answer for a force. A closed form that is off by a sign on ``b`` still
produces a positive number, which is why the arithmetic checks matter more than "it returns something".
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from pinneapple_physics.closed_form.crush import (
    ABRAMOWICZ_JONES_SQUARE,
    abramowicz_jones_crush_curve,
    abramowicz_jones_mean_crush_force,
)

SIGMA0 = 300.0e6           # Pa, flow stress of a 300 MPa steel
B = 0.060                  # m, 60 mm square section
T = 0.002                  # m, 2 mm wall


def test_the_two_published_forms_are_the_same_number() -> None:
    """``13.06 sigma0 b^(1/3) t^(5/3)`` and ``13.06 sigma0 (b/t)^(1/3) t^2`` are the paper's two statements.

    The implementation uses the second; this pins that it is the first, algebraically, so a sign error on ``b``
    (dividing instead of multiplying) cannot survive.
    """
    first_form = ABRAMOWICZ_JONES_SQUARE * SIGMA0 * B ** (1.0 / 3.0) * T ** (5.0 / 3.0)
    second_form = ABRAMOWICZ_JONES_SQUARE * SIGMA0 * (B / T) ** (1.0 / 3.0) * T**2
    assert math.isclose(first_form, second_form, rel_tol=1e-12)
    assert math.isclose(abramowicz_jones_mean_crush_force(SIGMA0, B, T), first_form, rel_tol=1e-12)


def test_the_answer_is_a_force_at_the_scale_a_square_tube_has() -> None:
    """The value for 60 x 2 mm of 300 MPa steel, and the specific energy absorption that goes with it.

    The tube's mass is ``4 b t L rho``; at a 70 % stroke the absorbed energy divided by that mass has to land in
    the range a steel crash box actually reaches (single-digit to ~20 kJ/kg). The wrong sign on ``b`` gives about
    6.5 times this force and ~60 kJ/kg, which is not a number any steel tube produces.
    """
    force = abramowicz_jones_mean_crush_force(SIGMA0, B, T)
    assert force == pytest.approx(4.87e4, rel=0.01), f"{force:.1f} N is not the 48.7 kN this section gives"
    curve = abramowicz_jones_crush_curve(SIGMA0, B, T, 0.400)
    assert 5.0e3 < curve.final_sea < 2.0e4, f"SEA {curve.final_sea / 1e3:.2f} kJ/kg is outside the steel range"


def test_the_force_grows_with_the_cube_root_of_the_section_and_the_five_thirds_of_the_wall() -> None:
    """The scaling the paper's form makes explicit, checked as a ratio rather than re-evaluated at one point."""
    base = abramowicz_jones_mean_crush_force(SIGMA0, B, T)
    assert abramowicz_jones_mean_crush_force(SIGMA0, 2 * B, T) == pytest.approx(base * 2 ** (1.0 / 3.0))
    assert abramowicz_jones_mean_crush_force(SIGMA0, B, 2 * T) == pytest.approx(base * 2 ** (5.0 / 3.0))
    assert abramowicz_jones_mean_crush_force(2 * SIGMA0, B, T) == pytest.approx(2 * base)


def test_a_doubled_wall_is_worth_far_more_than_a_doubled_section() -> None:
    """The design consequence of the exponents, stated as a number: the thickness is the lever."""
    thin = abramowicz_jones_mean_crush_force(SIGMA0, B, T)
    thicker = abramowicz_jones_mean_crush_force(SIGMA0, B, 2 * T)
    wider = abramowicz_jones_mean_crush_force(SIGMA0, 2 * B, T)
    assert thicker > 3.0 * thin > 0.0
    assert wider < 1.3 * thin


def test_the_constant_is_an_input_so_another_fitting_can_cite_its_own() -> None:
    """13.06 is the square-tube coefficient of the paper, not a physical constant."""
    default = abramowicz_jones_mean_crush_force(SIGMA0, B, T)
    halved = abramowicz_jones_mean_crush_force(SIGMA0, B, T, constant=ABRAMOWICZ_JONES_SQUARE / 2.0)
    assert halved == pytest.approx(default / 2.0)


@pytest.mark.parametrize("kwargs", [
    {"sigma0": 0.0}, {"sigma0": -1.0}, {"sigma0": float("nan")},
    {"b": 0.0}, {"b": -0.06}, {"t": 0.0}, {"t": -0.002},
])
def test_a_physical_input_that_cannot_be_crushed_is_refused(kwargs) -> None:
    values = {"sigma0": SIGMA0, "b": B, "t": T, **kwargs}
    with pytest.raises(ValueError, match="positive, finite"):
        abramowicz_jones_mean_crush_force(**values)


def test_the_energy_is_the_integral_of_the_force_it_reports() -> None:
    """The absorbed energy is the trapezoid of the reported force over the reported stroke, re-integrated here."""
    curve = abramowicz_jones_crush_curve(SIGMA0, B, T, 0.400)
    re_integrated = float(np.trapezoid(curve.force, curve.x))
    assert curve.final_energy == pytest.approx(re_integrated, rel=1e-12)
    assert np.all(np.diff(curve.energy) >= 0.0), "absorbed energy cannot go down over the stroke"


def test_the_specific_energy_absorption_is_the_energy_over_the_mass_of_the_wall() -> None:
    curve = abramowicz_jones_crush_curve(SIGMA0, B, T, 0.400, rho=7850.0)
    wall_volume = 4.0 * B * T * 0.400
    assert curve.mass == pytest.approx(7850.0 * wall_volume)
    assert curve.final_sea == pytest.approx(curve.final_energy / curve.mass)


def test_the_force_oscillates_once_per_fold_about_its_mean() -> None:
    """The curve is the mean force modulated by the folding wave, so its extremes bracket the mean."""
    curve = abramowicz_jones_crush_curve(SIGMA0, B, T, 0.400, amplitude=0.30)
    assert curve.force.max() <= curve.mean_force * 1.30 + 1e-9
    assert curve.force.min() >= curve.mean_force * 0.70 - 1e-9
    assert np.all(np.isfinite(curve.force)) and np.all(curve.force >= 0.0)


def test_the_stroke_is_the_fraction_of_the_length_that_folds() -> None:
    curve = abramowicz_jones_crush_curve(SIGMA0, B, T, 0.400, crush_fraction=0.70)
    assert curve.x[0] == 0.0
    assert curve.x[-1] == pytest.approx(0.280)


@pytest.mark.parametrize("kwargs", [
    {"crush_fraction": 0.0}, {"crush_fraction": 1.5}, {"amplitude": 1.0}, {"amplitude": -0.1}, {"n": 1},
])
def test_a_curve_request_that_makes_no_sense_is_refused(kwargs) -> None:
    with pytest.raises(ValueError):
        abramowicz_jones_crush_curve(SIGMA0, B, T, 0.400, **kwargs)
