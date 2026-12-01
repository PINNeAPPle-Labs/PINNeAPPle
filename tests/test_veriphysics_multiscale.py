"""Micro-macro consistency: the Hill-Mandel energy balance and the bounds an effective property must obey."""
import numpy as np
import pytest

from pinneapple_veriphysics.findings import FAIL, NOT_RUN, PASS
from pinneapple_veriphysics.multiscale import bounds, hill_mandel, multiscale_report, voigt_reuss

E_STIFF, E_SOFT = 200e9, 50e9


def _voigt_composite(n: int = 60, strain: float = 1e-3):
    """Two phases at equal strain: the stress is the phase average, and Hill-Mandel holds by construction."""
    eps = np.tile(np.diag([strain, 0.0, 0.0]), (n, 1, 1))
    phases = np.array([E_STIFF if i < n // 2 else E_SOFT for i in range(n)])
    stress = np.einsum("n,nij->nij", phases, eps)
    weights = np.full(n, 1.0 / n)
    macro_strain = np.diag([strain, 0.0, 0.0])
    macro_stress = np.einsum("n,nij->ij", weights, stress)
    return eps, stress, macro_strain, macro_stress, weights


def test_hill_mandel_holds_for_a_consistent_homogenisation():
    eps, stress, macro_e, macro_s, weights = _voigt_composite()
    result = hill_mandel(eps, stress, macro_e, macro_s, weights=weights)
    assert result.status == PASS and result.value < 1e-12


def test_hill_mandel_catches_macro_values_that_do_not_belong_to_the_micro_states():
    eps, stress, macro_e, macro_s, weights = _voigt_composite()
    inflated = macro_s * 1.05                     # a surrogate that hands back 5 % more stress than it integrated
    result = hill_mandel(eps, stress, macro_e, inflated, weights=weights)
    assert result.status == FAIL and result.value > 0.04


def test_hill_mandel_reports_not_run_when_there_is_nothing_to_balance():
    zero = np.zeros((3, 3, 3))
    assert hill_mandel(zero, zero, np.zeros((3, 3)), np.zeros((3, 3))).status == NOT_RUN


def test_weights_are_volume_fractions_not_weights():
    eps, stress, macro_e, macro_s, _ = _voigt_composite(4)
    with pytest.raises(ValueError, match="sum to 1"):
        hill_mandel(eps, stress, macro_e, macro_s, weights=np.ones(4))
    with pytest.raises(ValueError, match="non-negative"):
        hill_mandel(eps, stress, macro_e, macro_s, weights=np.array([1.0, -0.1, 0.05, 0.05]))


def test_the_bounds_bracket_the_effective_property():
    voigt, reuss = voigt_reuss([E_STIFF, E_SOFT], [1.0, 1.0])
    assert reuss < voigt
    assert bounds(voigt, phases=[E_STIFF, E_SOFT], volumes=[1.0, 1.0]).status == PASS
    assert bounds(reuss, phases=[E_STIFF, E_SOFT], volumes=[1.0, 1.0]).status == PASS
    too_stiff = bounds(voigt * 1.2, phases=[E_STIFF, E_SOFT], volumes=[1.0, 1.0])
    assert too_stiff.status == FAIL and "outside by" in too_stiff.message


def test_voigt_reuss_needs_positive_phases_and_matching_lengths():
    with pytest.raises(ValueError, match="one-dimensional"):
        voigt_reuss([1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="positive"):
        voigt_reuss([1.0, 0.0], [1.0, 1.0])


def test_the_report_says_which_half_did_not_run():
    eps, stress, macro_e, macro_s, weights = _voigt_composite()
    without_phases = multiscale_report(micro_strain=eps, micro_stress=stress, macro_strain=macro_e,
                                       macro_stress=macro_s, weights=weights)
    assert without_phases.coverage == 0.5 and without_phases.status == PASS
    assert "no effective property" in without_phases.not_run[0].message

    with_phases = multiscale_report(micro_strain=eps, micro_stress=stress, macro_strain=macro_e,
                                    macro_stress=macro_s, weights=weights,
                                    effective=E_STIFF * 0.5 + E_SOFT * 0.5,
                                    phases=[E_STIFF, E_SOFT], volumes=[1.0, 1.0])
    assert with_phases.coverage == 1.0 and with_phases.status == PASS, with_phases.render()
