"""Scalar-array regressions for the explicit spectral shell cutoff."""
import numpy as np
import pytest

from pinneapple_analysis.validation.spectral import energy_spectrum


@pytest.mark.parametrize("kmax", [-2, 8, 1.7, 2.0, "2", True, np.bool_(False), float("nan"), float("inf")])
def test_invalid_shell_cutoff_is_rejected(kmax):
    samples = np.cos(2 * np.pi * np.arange(8) / 8)
    with pytest.raises(ValueError, match="kmax"):
        energy_spectrum(samples, 1, kmax=kmax)


def test_default_zero_and_inclusive_nyquist_are_unchanged():
    samples = 2 + np.cos(2 * np.pi * np.arange(8) / 8)
    k, energy = energy_spectrum(samples, 1)
    np.testing.assert_array_equal(k, np.arange(5))
    assert len(k) == len(energy)
    assert energy.sum() == pytest.approx(np.mean(samples**2))

    boundary_k, boundary_energy = energy_spectrum(samples, 1, kmax=np.int64(4))
    np.testing.assert_array_equal(boundary_k, k)
    np.testing.assert_allclose(boundary_energy, energy)

    zero_k, zero_energy = energy_spectrum(samples, 1, kmax=0)
    np.testing.assert_array_equal(zero_k, [0])
    np.testing.assert_allclose(zero_energy, [4.0])


def test_rectangular_corner_shell_is_a_valid_explicit_cutoff():
    # The corner mode of this scalar checkerboard has radius sqrt(3**2 + 4**2) = 5.
    samples = (-1.0) ** (np.arange(6)[:, None] + np.arange(8)[None, :])
    default_k, default_energy = energy_spectrum(samples, 2)
    np.testing.assert_array_equal(default_k, np.arange(4))
    np.testing.assert_allclose(default_energy, 0.0, atol=1e-14)

    k, energy = energy_spectrum(samples, 2, kmax=5)
    np.testing.assert_array_equal(k, np.arange(6))
    assert len(k) == len(energy)
    assert energy[-1] == pytest.approx(1.0)
    assert energy.sum() == pytest.approx(np.mean(samples**2))
    with pytest.raises(ValueError, match="kmax"):
        energy_spectrum(samples, 2, kmax=6)
