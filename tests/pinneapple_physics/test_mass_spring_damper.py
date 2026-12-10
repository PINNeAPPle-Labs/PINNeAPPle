"""The mass-spring-damper component: the closed form in the three regimes, the two numerical references, the energy.

The reference values are not invented: the closed form is the textbook one (Thomson and Dahleh, ch. 2), the
steady-state amplitude under a harmonic load is ``F0 / (C omega_n)`` at resonance, the static limit is ``F/K``, and the
convergence orders are RK4's fourth and Newmark's second.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from pinneapple_physics.mechanical import REGIMES, MassSpringDamper, rk4

T = np.linspace(0.0, 10.0, 2001)


def _sdof(zeta: float, *, mass: float = 1.0, stiffness: float = 10.0, u0: float = 1.0, v0: float = 0.0):
    return MassSpringDamper(mass=mass, damping=zeta * 2.0 * math.sqrt(stiffness * mass), stiffness=stiffness,
                            initial_displacement=u0, initial_velocity=v0)


# --------------------------------------------------------------------------- parameters
def test_parameters_of_the_regimes():
    under = _sdof(0.1)
    assert under.regime == "underdamped"
    assert under.damping_ratio == pytest.approx(0.1, rel=1e-12)
    assert under.natural_frequency == pytest.approx(math.sqrt(10.0), rel=1e-12)
    assert under.damped_frequency == pytest.approx(math.sqrt(10.0) * math.sqrt(1 - 0.01), rel=1e-12)
    assert under.logarithmic_decrement == pytest.approx(2 * math.pi * 0.1 / math.sqrt(1 - 0.01), rel=1e-12)

    assert _sdof(1.0).regime == "critically damped"
    assert _sdof(1.0).damped_frequency == 0.0
    assert math.isnan(_sdof(1.0).logarithmic_decrement)

    over = _sdof(2.0)
    assert over.regime == "overdamped"
    assert over.regime in REGIMES
    assert over.critical_damping == pytest.approx(2 * math.sqrt(10.0), rel=1e-12)


def test_invalid_parameters_are_refused():
    with pytest.raises(ValueError, match="mass must be positive"):
        MassSpringDamper(mass=0.0)
    with pytest.raises(ValueError, match="stiffness must be positive"):
        MassSpringDamper(stiffness=0.0)
    with pytest.raises(ValueError, match="damping must be non-negative"):
        MassSpringDamper(damping=-1.0)
    with pytest.raises(TypeError, match="unknown parameter"):
        MassSpringDamper().with_parameters(weight=2.0)


# --------------------------------------------------------------------------- the closed form
@pytest.mark.parametrize("zeta", [0.0, 0.05, 0.5, 1.0, 2.0, 5.0])
def test_the_closed_form_satisfies_its_own_equation_of_motion(zeta: float):
    system = _sdof(zeta)
    response = system.free_response(T)
    assert system.relative_residual(response) < 1e-12
    assert response.displacement[0] == pytest.approx(system.initial_displacement)
    assert response.velocity[0] == pytest.approx(system.initial_velocity)


@pytest.mark.parametrize("zeta", [0.05, 1.0, 3.0])
def test_the_derivatives_are_analytic_and_not_differenced(zeta: float):
    system = _sdof(zeta)
    response = system.free_response(T)
    h = T[1] - T[0]
    dv = np.gradient(response.displacement, h)
    da = np.gradient(response.velocity, h)
    inner = slice(5, -5)
    scale_v = np.max(np.abs(response.velocity))
    scale_a = np.max(np.abs(response.acceleration))
    assert np.max(np.abs(dv[inner] - response.velocity[inner])) / scale_v < 2e-3
    assert np.max(np.abs(da[inner] - response.acceleration[inner])) / scale_a < 2e-2


def test_the_signal_carries_the_damped_frequency_and_the_damping_ratio():
    system = _sdof(0.05)
    response = system.free_response(T)
    assert response.frequency_estimate() == pytest.approx(system.damped_frequency / (2 * math.pi), rel=1e-3)
    assert response.energy_decay_rate(system.mass, system.stiffness) == pytest.approx(
        system.damping_ratio * system.natural_frequency, rel=5e-3)


def test_a_non_oscillatory_response_has_no_frequency():
    assert math.isnan(_sdof(1.0).free_response(T).frequency_estimate())
    assert math.isnan(_sdof(3.0).free_response(T).frequency_estimate())


# --------------------------------------------------------------------------- numerical references
def test_runge_kutta_converges_at_fourth_order():
    system = _sdof(0.05)
    errors = []
    for n in (201, 401, 801):
        t = np.linspace(0.0, 10.0, n)
        exact = system.free_response(t)
        numeric = system.response(t, method="rk4")
        errors.append(float(np.max(np.abs(numeric.displacement - exact.displacement))))
    ratio = errors[0] / errors[1], errors[1] / errors[2]
    assert min(ratio) > 8.0                   # 16 for a fourth-order method; the grid is not yet asymptotic at 201
    assert max(ratio) < 40.0


def test_runge_kutta_and_newmark_agree_with_the_closed_form():
    system = _sdof(0.08)
    exact = system.free_response(T)
    for method, tolerance in (("rk4", 1e-6), ("newmark", 1e-3)):
        numeric = system.response(T, method=method)
        assert float(numeric.compare(exact)["displacement_relative_l2"]) < tolerance, method
        assert system.relative_residual(numeric) < 1e-8


def test_the_forced_response_reaches_the_static_limit_and_the_resonant_amplitude():
    stiffness, mass, zeta = 10.0, 1.0, 0.2
    load = 5.0
    constant = MassSpringDamper(mass, zeta * 2 * math.sqrt(stiffness * mass), stiffness, 0.0, 0.0,
                                force=lambda t: load)
    t = np.linspace(0.0, 40.0, 4001)
    settled = constant.response(t, method="newmark")
    assert settled.displacement[-1] / (load / stiffness) == pytest.approx(1.0, rel=1e-3)

    # at resonance the steady-state amplitude is F0 / (C w_n) = F0 / (2 zeta K)
    w = math.sqrt(stiffness / mass)
    harmonic = MassSpringDamper(mass, zeta * 2 * math.sqrt(stiffness * mass), stiffness, 0.0, 0.0,
                                force=lambda tt: load * math.sin(w * tt))
    long = harmonic.response(t, method="newmark")
    expected = load / (2 * zeta * stiffness)
    assert np.max(np.abs(long.displacement[t > 20.0])) / expected == pytest.approx(1.0, rel=2e-2)


def test_rk4_refuses_a_ragged_system():
    with pytest.raises(ValueError, match="disagree in size"):
        rk4(np.eye(2), 1.0, np.eye(3), None, np.linspace(0, 1, 5), u0=np.zeros(3), v0=np.zeros(3))


# --------------------------------------------------------------------------- energy
def test_the_energy_balance_holds_and_the_energy_decays():
    system = _sdof(0.1)
    response = system.free_response(T)
    assert system.relative_energy_defect(response) < 1e-12
    energy = system.energy(response)
    assert energy[0] == pytest.approx(0.5 * system.stiffness, rel=1e-12)     # all of it elastic at t = 0
    assert np.all(np.diff(energy) <= 1e-12)                                  # a passive system never gains energy
    assert energy[-1] < 1e-2 * energy[0]                                     # and after 10 s it has lost almost all


def test_the_energy_defect_is_the_residual_times_the_velocity():
    """The claim this package makes about its own evidence: the two checks are one, weighted differently."""
    system = _sdof(0.1)
    numeric = system.response(T, method="newmark")
    defect = system.energy_balance_defect(numeric)
    predicted = -numeric.velocity * system.equation_residual(numeric)
    scale = system.energy_rate_scale(numeric)          # a physical power, not the defect's own rounding level
    assert np.max(np.abs(defect - predicted)) / scale < 1e-9


def test_a_response_with_a_growing_energy_is_visible():
    t = np.linspace(0.0, 10.0, 201)
    growing = np.exp(0.2 * t) * np.cos(3.165 * t)
    response = type(_sdof(0.1).free_response(t))(t, growing, np.gradient(growing, t[1] - t[0]),
                                                 np.gradient(np.gradient(growing, t[1] - t[0]), t[1] - t[0]),
                                                 label="growing")
    system = _sdof(0.1)
    assert system.relative_residual(response) > 1e-2
    assert system.energy(response)[-1] > 10 * system.energy(response)[0]
