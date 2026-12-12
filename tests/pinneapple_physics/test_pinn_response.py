"""The learned response: the forward PINN of ``pp.solve`` and the inverse PINN of the trainer, on the same checks.

Both are measured here rather than asserted. The numbers in the comments are what this machine produced with the
arguments the tests use, so a regression in the training route shows up as a failing assertion and not as a slow drift.

The point of the file is the second half of every test: the response a network produces goes through
:func:`pinneapple_veriphysics.structural_dynamics.verify`, which knows nothing about networks -- it asks for the three
channels, the equation of motion and a reference, exactly as it does for Runge-Kutta.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from pinneapple_physics.mechanical import MassSpringDamper
from pinneapple_physics.mechanical.pinn import PINNFit, forward_pinn, inverse_pinn
from pinneapple_veriphysics.structural_dynamics import verify

SYSTEM = MassSpringDamper(mass=1.0, damping=0.5, stiffness=10.0, initial_displacement=1.0)


def test_the_inverse_pinn_identifies_the_parameters_it_was_given_data_from():
    """600 epochs, 6 s: K within 6 % and C within 15 % of the truth on this machine (25 % is the asserted bound)."""
    t = np.linspace(0.0, 6.0, 300)
    measured = SYSTEM.free_response(t).displacement
    fit = inverse_pinn(SYSTEM, t, measured, epochs=600)
    assert set(fit.identified) == {"stiffness", "damping"}
    errors = fit.errors_against(SYSTEM)
    assert errors["stiffness"] < 0.25, errors
    assert errors["damping"] < 0.25, errors
    assert fit.epochs == 600 and fit.wall_time_s > 0
    assert "identified" in str(fit)


def test_the_inverse_pinn_can_hold_the_mass_and_the_damping_and_identify_one_parameter():
    """The branch that fixes a parameter, not its accuracy: at this budget only the structure is asserted.

    Its convergence is slower than the two-parameter case on this machine (K is still 48 % off at 800 epochs and 3.6 %
    off at 1200), so a number here would be a claim about the budget and not about the route.
    """
    t = np.linspace(0.0, 6.0, 240)
    measured = SYSTEM.free_response(t).displacement
    fit = inverse_pinn(SYSTEM, t, measured, unknown=("stiffness",), epochs=100)
    assert set(fit.identified) == {"stiffness"}
    assert set(fit.meta["fixed"]) == {"mass", "damping"}
    assert fit.meta["fixed"]["damping"] == pytest.approx(SYSTEM.damping)
    assert fit.response.displacement.shape == (501,)


def test_the_learned_response_carries_the_three_channels_and_the_verification_reads_them():
    t = np.linspace(0.0, 6.0, 240)
    measured = SYSTEM.free_response(t).displacement
    fit = inverse_pinn(SYSTEM, t, measured, epochs=300)
    response = fit.response
    assert response.displacement.shape == response.velocity.shape == response.acceleration.shape == response.t.shape
    assert np.all(np.isfinite(response.acceleration))
    report = verify(response, system=SYSTEM, reference=SYSTEM.free_response(response.t))
    # a network that has seen 300 epochs is not the closed form: the report is expected to say so, and what is
    # asserted is that every check ran and produced a verdict, not that it passed
    assert report.coverage == pytest.approx(7 / 8)
    assert {r.status for r in report.ran} <= {"pass", "fail"}


def test_the_forward_pinn_produces_a_response_that_fails_the_reference_at_a_short_budget():
    """The report working, not a defect: 300 epochs of ``pp.solve`` is not the closed form, and the residual says so."""
    fit = forward_pinn(SYSTEM, 6.0, epochs=300, n_collocation=512, hidden_dim=32, n_layers=3)
    assert fit.response.label == "pinn"
    assert fit.wall_time_s > 0 and fit.epochs == 300
    residual = SYSTEM.relative_residual(fit.response)
    assert math.isfinite(residual)
    report = verify(fit.response, system=SYSTEM, reference=SYSTEM.free_response(fit.response.t))
    assert report.status == "fail"                       # an under-trained network is not reported as a pass
    assert any(r.name == "equation of motion" for r in report.ran)


def test_a_short_budget_is_not_a_pass_and_the_message_says_why():
    fit = forward_pinn(SYSTEM, 4.0, epochs=150, n_collocation=256, hidden_dim=24, n_layers=2)
    report = verify(fit.response, system=SYSTEM, reference=SYSTEM.free_response(fit.response.t))
    failed = {r.name for r in report.failed}
    assert "reference agreement" in failed or "equation of motion" in failed


def test_the_inputs_are_validated():
    with pytest.raises(ValueError, match="t_end must be positive"):
        forward_pinn(SYSTEM, 0.0, epochs=10)
    with pytest.raises(ValueError, match="at least four observations"):
        inverse_pinn(SYSTEM, [0.0, 1.0], [1.0, 0.5], epochs=5)
    with pytest.raises(ValueError, match="strictly increasing"):
        inverse_pinn(SYSTEM, [0.0, 2.0, 1.0, 3.0], [1.0, 0.5, 0.4, 0.3], epochs=5)
    with pytest.raises(KeyError, match="unknown parameter"):
        inverse_pinn(SYSTEM, np.linspace(0, 1, 10), np.zeros(10), unknown=("weight",), epochs=5)


def test_a_fit_reports_its_own_cost_and_can_be_read_as_a_dict():
    t = np.linspace(0.0, 4.0, 200)
    fit = inverse_pinn(SYSTEM, t, SYSTEM.free_response(t).displacement, epochs=100)
    payload = fit.to_dict()
    assert {"response", "identified", "wall_time_s", "epochs"} <= set(payload)
    assert isinstance(fit, PINNFit) and payload["epochs"] == 100
