"""Thermodynamic verification: the inequalities, the residual maps, and the reference J2 law as the oracle."""
import numpy as np
import pytest

from pinneapple_veriphysics import thermodynamics as T
from pinneapple_veriphysics.check_record import CheckReport, CheckResult
from pinneapple_veriphysics.constitutive_reference import J2Material
from pinneapple_veriphysics.findings import FAIL, NOT_RUN, PASS

MATERIAL = J2Material(E=210e9, nu=0.3, sigma_y0=250e6, H=5e9, C_kin=10e9)
EYE = np.eye(3)


def _uniaxial_path(steps: int, increment: float = 3e-4) -> tuple[np.ndarray, np.ndarray]:
    """A monotonic uniaxial-stress path through the reference law: strains (n, 3, 3) and the plastic variable."""
    state, strains, plastic = MATERIAL.initial_state(), [], []
    for _ in range(steps):
        state, _ = MATERIAL.uniaxial_stress_step(state, increment)
        strains.append(state["strain"].copy())
        plastic.append(float(state["p"][0]))
    return np.array(strains), np.array(plastic)


def _cyclic_path(cycles: int = 4, amplitude: float = 6e-4, steps_per_leg: int = 12):
    """Load, unload, reverse: the path where ratcheting and dissipation show up."""
    state, strains, plastic = MATERIAL.initial_state(), [], []
    for _ in range(cycles):
        for sign in (1.0, -1.0):
            for _ in range(steps_per_leg):
                state, _ = MATERIAL.uniaxial_stress_step(state, sign * amplitude)
                strains.append(state["strain"].copy())
                plastic.append(float(state["p"][0]))
    return np.array(strains), np.array(plastic)


# ---------------------------------------------------------------------------------------------- the pieces
def test_double_dot_and_deviator():
    stress = np.diag([2.0, -1.0, -1.0])
    np.testing.assert_allclose(T.double_dot(stress, EYE), [0.0])
    dev = T.deviator(stress)
    assert np.trace(dev) == pytest.approx(0.0)
    np.testing.assert_allclose(dev, stress)          # already deviatoric
    np.testing.assert_allclose(T.deviator(np.eye(3)), np.zeros((3, 3)), atol=1e-15)


def test_clausius_duhem_reports_the_worst_state_and_the_scale():
    stress = np.array([np.diag([10.0, 0.0, 0.0]), np.diag([10.0, 0.0, 0.0])])
    rate = np.array([np.diag([1.0, 0.0, 0.0]), np.diag([1.0, 0.0, 0.0])])
    good = T.clausius_duhem(stress, rate, np.array([1.0, 5.0]))
    assert good.status == PASS and good.value == 0.0
    bad = T.clausius_duhem(stress, rate, np.array([15.0, 20.0]))
    assert bad.status == FAIL and bad.value == pytest.approx(10.0 / 17.5)   # scale = the larger term
    assert "2 of 2 state(s) violate" in bad.message
    assert T.clausius_duhem(np.zeros((2, 3, 3)), np.zeros((2, 3, 3)), np.zeros(2)).status == NOT_RUN


def test_second_law_and_entropy_production_of_fourier_conduction():
    k = 2.0
    gradient = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    flux = -k * gradient                     # Fourier: q = -k grad T
    production = T.entropy_production(flux, gradient, np.array([300.0, 350.0]))
    assert np.all(production > 0)
    assert T.second_law(production).status == PASS
    assert T.second_law(-production).status == FAIL
    with pytest.raises(ValueError, match="absolute temperature"):
        T.entropy_production(flux, gradient, np.array([-1.0, 300.0]))


def test_first_law_says_which_balance_it_checked():
    stress = np.diag([1.0, 0.0, 0.0])[None]
    rate = np.diag([1.0, 0.0, 0.0])[None]
    adiabatic = T.first_law(stress, rate, np.array([1.0]))
    assert adiabatic.status == PASS and "no thermal term declared" in adiabatic.message
    with_thermal = T.first_law(stress, rate, np.array([1.0]), heat_flux_divergence=np.array([0.0]),
                               heat_source=np.array([0.0]))
    assert with_thermal.status == PASS and "-div q + r" in with_thermal.message
    assert T.first_law(stress, rate, np.array([3.0])).status == FAIL


def test_stress_must_be_the_derivative_of_the_declared_free_energy():
    strain = np.diag([1e-3, -2e-4, -2e-4])
    sigma = MATERIAL.elastic_stress(strain, np.zeros((3, 3)))
    assert T.stress_from_free_energy(sigma, MATERIAL.free_energy_gradient(strain), tol=1e-9).status == PASS
    assert T.stress_from_free_energy(sigma, 1.1 * MATERIAL.free_energy_gradient(strain)).status == FAIL


def test_an_internal_variable_that_can_only_grow_must_not_decrease():
    assert T.monotone_internal_variable([0.0, 0.1, 0.1, 0.4], name="p").status == PASS
    assert T.monotone_internal_variable([0.0, 0.4, 0.1], name="p").status == FAIL
    assert T.monotone_internal_variable([0.5], name="p").status == NOT_RUN


# ---------------------------------------------------------------------------------------------- the oracle
def test_the_reference_law_is_on_the_yield_surface_after_yield_and_matches_the_closed_form():
    strains, plastic = _uniaxial_path(40)
    state = MATERIAL.initial_state()
    for strain in strains:
        state, sigma = MATERIAL.integrate(state, strain - state["strain"])
    assert abs(MATERIAL.yield_function(state)) < 1e-6 * MATERIAL.sigma_y0
    assert plastic[-1] > 0.0
    assert sigma[0, 0] == pytest.approx(MATERIAL.uniaxial_stress_analytic(float(state["p"][0])), rel=1e-9)


def test_the_reference_law_satisfies_the_dissipation_inequality_on_a_monotonic_path():
    strains, plastic = _uniaxial_path(40)
    scan = T.scan_path(MATERIAL.as_model(), strains, free_energy=MATERIAL.free_energy,
                       state=MATERIAL.initial_state(), monotone=("p",))
    report = scan.report()
    assert report.status == PASS, report.render()
    assert report.coverage == 1.0
    assert scan.dissipation is not None and scan.dissipation.min() > 0
    # plastic loading dissipates more than elastic loading: the map has structure, not just a sign
    assert np.all(scan.dissipation[plastic[1:] > 0] > 0)
    assert {r.name: r.status for r in report.results}["monotone p"] == PASS


def test_elastic_unloading_dissipates_almost_nothing():
    strains, _ = _uniaxial_path(20)
    unloading = np.concatenate([strains, strains[-1] - 0.5 * np.cumsum(np.diff(strains, axis=0), axis=0)])
    scan = T.scan_path(MATERIAL.as_model(), unloading, free_energy=MATERIAL.free_energy,
                       state=MATERIAL.initial_state())
    assert scan.dissipation is not None
    elastic = scan.dissipation[-10:]
    assert np.all(elastic >= -1e-6 * np.max(np.abs(scan.dissipation)))


def test_a_cyclic_path_stays_admissible_and_accumulates_plastic_strain():
    strains, plastic = _cyclic_path()
    assert np.all(np.diff(plastic) >= 0)                        # the internal variable only grows
    scan = T.scan_path(MATERIAL.as_model(), strains, free_energy=MATERIAL.free_energy,
                       state=MATERIAL.initial_state(), monotone=("p",))
    assert scan.report().status == PASS, scan.report().render()
    assert plastic[-1] > plastic[0]


def test_an_inflated_free_energy_is_caught_by_the_inequality():
    """The detection power the front claims: a model whose declared free energy is 20 % too large dissipates
    negative energy on the same path, and the check finds it without knowing the architecture."""
    strains, _ = _uniaxial_path(40)
    model = MATERIAL.as_model()
    honest = T.scan_path(model, strains, free_energy=MATERIAL.free_energy, state=MATERIAL.initial_state())
    inflated = T.scan_path(model, strains, state=MATERIAL.initial_state(),
                           free_energy=lambda strain, state: 1.2 * MATERIAL.free_energy(strain, state))
    assert honest.report().status == PASS
    assert inflated.report().status == FAIL
    assert inflated.dissipation.min() < 0


def test_without_a_declared_free_energy_the_dissipation_is_not_run_not_a_pass():
    strains, _ = _uniaxial_path(10)
    scan = T.scan_path(MATERIAL.as_model(), strains, state=MATERIAL.initial_state())
    report = scan.report()
    assert report.coverage == 0.0 and report.status == NOT_RUN
    assert any("no free energy declared" in note for note in report.notes)
    assert scan.dissipation is None


# ---------------------------------------------------------------------------------------------- the record
def test_a_report_never_reads_better_than_its_weakest_record():
    report = CheckReport.of("x", [CheckResult("a", PASS, value=1.0), CheckResult("b", NOT_RUN)])
    assert report.status == PASS and report.coverage == 0.5
    assert CheckReport.of("x", [CheckResult("a", PASS, value=1.0), CheckResult("b", FAIL, value=2.0)]).status == FAIL
    assert CheckReport.of("x", [CheckResult("a", NOT_RUN), CheckResult("b", NOT_RUN)]).status == NOT_RUN
    assert CheckReport.of("x", []).status == NOT_RUN and CheckReport.of("x", []).coverage == 0.0
    with pytest.raises(ValueError, match="measured value"):
        CheckResult("a", PASS)
    with pytest.raises(ValueError, match="status must be"):
        CheckResult("a", "probably fine", value=1.0)
