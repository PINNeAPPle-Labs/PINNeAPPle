"""The chain: the matrices, the closed-form spectrum, modal superposition as the exact reference, localised damage.

The closed form used here is the textbook one for a uniform chain of ``n`` equal masses between two fixed supports,
``omega_k = 2 sqrt(k/m) sin(k pi / (2 (n + 1)))`` (Clough and Penzien, ch. 12), so the test is against theory and not
against another run of the same code.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from pinneapple_physics.mechanical import ChainSystem, Damage, MassSpringDamper, NodeCoupling

T = np.linspace(0.0, 4.0, 801)


@pytest.mark.parametrize("n", [1, 2, 4, 6])
def test_the_spectrum_matches_the_closed_form_of_a_uniform_chain(n: int):
    mass, stiffness = 2.0, 50.0
    chain = ChainSystem.uniform(n, mass=mass, stiffness=stiffness)
    expected = np.array([2.0 * math.sqrt(stiffness / mass) * math.sin(k * math.pi / (2 * (n + 1)))
                         for k in range(1, n + 1)])
    assert np.allclose(chain.omega_n(), expected, rtol=1e-12)


def test_the_matrices_are_the_ones_of_the_chain():
    chain = ChainSystem((1.0, 2.0, 3.0), (10.0, 20.0, 30.0, 40.0))
    assert np.allclose(chain.mass_matrix(), np.diag([1.0, 2.0, 3.0]))
    k = chain.stiffness_matrix()
    assert np.allclose(k, k.T)
    assert np.allclose(np.diag(k), [30.0, 50.0, 70.0])          # k_i + k_{i+1}
    assert np.allclose([k[0, 1], k[1, 2], k[2, 1]], [-20.0, -30.0, -30.0])
    assert np.allclose(k[0, 2], 0.0)                             # tridiagonal: no second neighbour
    alpha, beta = chain.rayleigh()
    assert np.allclose(chain.damping_matrix(), alpha * chain.mass_matrix() + beta * k)


def test_the_damping_of_each_mode_is_the_rayleigh_one_it_was_fitted_to():
    chain = ChainSystem.uniform(5, mass=1.0, stiffness=100.0, damping_ratios=(0.02, 0.03))
    alpha, beta = chain.rayleigh()
    w = chain.omega_n()
    assert np.allclose(chain.modal_damping_ratios(), (alpha / w + beta * w) / 2.0, rtol=1e-10)
    assert chain.modal_damping_ratios()[0] == pytest.approx(0.02, rel=1e-9)
    assert chain.modal_damping_ratios()[1] == pytest.approx(0.03, rel=1e-9)


def test_modal_superposition_is_the_exact_reference():
    chain = ChainSystem.uniform(5, mass=1.0, stiffness=100.0, damping_ratios=(0.02, 0.03))
    u0 = np.zeros(5)
    u0[0] = 0.01
    exact = chain.modal_response(T, u0=u0)
    assert chain.relative_residual(exact) < 1e-12
    assert chain.relative_energy_defect(exact) < 1e-11
    for method, tolerance in (("rk4", 1e-4), ("newmark", 1e-2)):
        numeric = chain.integrate(T, method=method, u0=u0)
        error = np.max(np.abs(numeric.displacement - exact.displacement)) / np.max(np.abs(exact.displacement))
        assert error < tolerance, (method, error)


def test_modal_superposition_agrees_with_the_single_dof_component():
    """A chain of one mass *is* the component -- with both springs in parallel, so its effective stiffness is 2k."""
    chain = ChainSystem((1.0,), (10.0, 10.0), damping_ratios=(0.05,))
    effective = 20.0
    sdof = MassSpringDamper(mass=1.0, damping=2 * 0.05 * math.sqrt(effective), stiffness=effective,
                            initial_displacement=1.0, initial_velocity=0.0)
    a = chain.modal_response(T, u0=[1.0])
    b = sdof.free_response(T)
    assert np.allclose(a.displacement[:, 0], b.displacement, rtol=1e-12, atol=1e-14)


def test_damage_reduces_the_stiffness_of_one_element_and_nothing_else():
    chain = ChainSystem.uniform(6, mass=1.0, stiffness=100.0)
    damaged = chain.with_damage(2, 0.3)
    assert damaged.damage == Damage(2, 0.3)
    assert damaged.masses == chain.masses
    assert damaged.stiffnesses[:2] == chain.stiffnesses[:2]
    assert damaged.stiffnesses[2] == pytest.approx(70.0)
    assert damaged.stiffnesses[3] == pytest.approx(100.0)
    assert damaged.undamaged().stiffnesses == pytest.approx(chain.stiffnesses)
    assert damaged.undamaged().damage is None
    assert np.all(damaged.omega_n() < chain.omega_n() + 1e-12)


def test_a_symmetric_chain_cannot_tell_mirror_damage_apart():
    """The ambiguity the identification reports, asserted at the physics level: identical frequencies, not similar."""
    chain = ChainSystem.uniform(6, mass=1.0, stiffness=100.0)
    for element in range(chain.n_dof + 1):
        mirror = chain.n_dof - element
        if mirror < 0 or mirror == element:
            continue
        a = chain.with_damage(element, 0.2)
        b = chain.with_damage(mirror, 0.2)
        assert np.allclose(a.omega_n(), b.omega_n(), rtol=1e-10), (element, mirror)


def test_damage_parameters_are_validated():
    with pytest.raises(ValueError, match="severity must be in"):
        Damage(0, 0.0)
    with pytest.raises(ValueError, match="severity must be in"):
        Damage(0, 1.0)
    chain = ChainSystem.uniform(3, mass=1.0, stiffness=100.0)
    with pytest.raises(ValueError, match="out of range"):
        chain.with_damage(7, 0.2)
    with pytest.raises(ValueError, match="needs 4 springs"):
        ChainSystem((1.0, 1.0, 1.0), (10.0, 10.0))
    with pytest.raises(ValueError, match="one damping ratio"):
        ChainSystem.uniform(3, damping_ratios=(0.02, 0.03, 0.04))


def test_a_damaged_chain_reports_the_mode_that_moved_most():
    chain = ChainSystem.uniform(6, mass=1.0, stiffness=100.0)
    damaged = chain.with_damage(1, 0.2)
    shift = damaged.frequency_shift(chain)
    assert np.all(shift < 0)                                     # losing stiffness lowers every frequency
    assert int(np.argmax(np.abs(shift))) != 0                    # and not necessarily the first one


# --------------------------------------------------------------------------- the junction between two elements
def test_a_junction_balance_is_the_row_of_the_assembled_residual():
    chain = ChainSystem.uniform(4)
    u0 = np.zeros(4)
    u0[0] = 1.0
    response = chain.modal_response(T, u0=u0)
    assembled = chain.equation_residual(response)
    for coupling in chain.couplings():
        assert np.allclose(coupling.residual(response), assembled[:, coupling.node], atol=1e-9)
        assert coupling.relative_residual(response) < 1e-12


def test_a_junction_says_which_two_elements_meet_there():
    chain = ChainSystem.uniform(3, mass=1.0, stiffness=100.0)
    first, middle, last = chain.couplings()
    assert (first.elements, middle.elements, last.elements) == ((0, 1), (1, 2), (2, 3))
    assert first.name == "chain/node0" and last.describe()["node"] == 2
    assert [c.chain for c in chain.couplings()] == [chain, chain, chain]


def test_the_junction_force_comes_from_its_own_element():
    chain = ChainSystem.uniform(3, mass=1.0, stiffness=100.0)
    response = chain.modal_response(T, u0=np.array([1.0, 0.0, 0.0]))
    coupling = chain.couplings()[1]
    left = coupling._element_force(response, 1)
    right = coupling._element_force(response, 2)
    # the two elements at the junction carry different forces; what balances them is the node's inertia
    assert not np.allclose(left, right)
    assert np.allclose(coupling.residual(response), 0.0, atol=1e-9)


def test_a_node_that_is_not_a_degree_of_freedom_is_refused():
    chain = ChainSystem.uniform(3)
    with pytest.raises(ValueError, match="not a degree of freedom"):
        NodeCoupling(chain, 3)


def test_one_mass_between_two_walls_has_two_junctions_and_two_springs():
    chain = ChainSystem.uniform(1, mass=1.0, stiffness=10.0)
    coupling = chain.couplings()[0]
    assert coupling.elements == (0, 1)
    # both ends are fixed supports: the node sees 2k, which is what a one-mass chain has
    assert chain.stiffness_matrix()[0, 0] == pytest.approx(20.0)
    response = chain.modal_response(T, u0=np.array([1.0]))
    assert coupling.relative_residual(response) < 1e-12
