"""The two process solvers behind ``pp_semiconductor`` and ``pp_chippackaging``, each against what it generalises.

The families used to learn a *formula* (``erfc``, Timoshenko's strip). These solvers are the references that replace
it, so each one is held to the closed form it must reproduce in the limit, and to the property that makes it usable
as a surrogate target at all -- mass conservation for the dopant, equilibrium for the stack, and a value that does
not move with the grid for the peel (its pointwise value at a free edge is singular, and a singular value is not a
target).
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.special import erfc

from pinneapple_simulation.numerical_solvers.chip_process import (
    Layer,
    dopant_profile,
    layered_thermal_stress,
)

SILICON = dict(young_pa=120e9, poisson=0.33, cte_per_k=2.5e-6)


# ------------------------------------------------------------------------------------------------ dopant diffusion
def _erfc_reference(profile, d_um2_h: float, hours: float, cs: float) -> np.ndarray:
    return cs * erfc(profile.depth_um / (2.0 * np.sqrt(d_um2_h * hours)))


def _centre_column(profile) -> np.ndarray:
    return profile.concentration_cm3[:, profile.lateral_um.size // 2]


def test_constant_diffusivity_reproduces_the_erfc_solution_and_refines_towards_it():
    """The reference: ``C_s erfc(x / 2√(Dt))`` is the exact answer for a constant D on a semi-infinite wafer."""
    d, hours, cs = 0.05, 2.0, 1e20
    errors = []
    for nx in (60, 240):
        profile = dopant_profile(depth_um=20.0, window_um=8.0, lateral_um=8.0, diffusivity_um2_h=d, hours=hours,
                                 surface_cm3=cs, exponent=0.0, background_fraction=1.0, nx=nx, ny=40,
                                 max_steps=1200)
        errors.append(float(np.max(np.abs(_centre_column(profile) - _erfc_reference(profile, d, hours, cs)) / cs)))
    assert errors[-1] < 2e-2, errors
    assert errors[-1] < errors[0], f"refining the grid made it worse: {errors}"


def test_the_scheme_conserves_the_dopant():
    """Flux form means every cell that loses gains its neighbour: a step with no surface held moves nothing in total."""
    from pinneapple_simulation.numerical_solvers.chip_process import _diffusion_step

    rng = np.random.default_rng(0)
    c = rng.uniform(0.5, 1.0, size=(24, 24)) * 1e20
    stepped = _diffusion_step(c, dt=1e-3, dz=0.1, dy=0.1, d_min=0.05, d_max=0.05, m=0.0, cs=1e20)
    assert abs(float(stepped.sum()) - float(c.sum())) / float(c.sum()) < 1e-12, "the step created or destroyed dopant"

    profile = dopant_profile(depth_um=8.0, window_um=2.0, lateral_um=8.0, diffusivity_um2_h=0.05, hours=1.0,
                             surface_cm3=1e20, exponent=0.0, background_fraction=1.0, nx=64, ny=64)
    assert np.all(profile.concentration_cm3 >= 0.0), "the concentration went negative"
    assert np.all(np.isfinite(profile.concentration_cm3))


def test_a_concentration_dependent_diffusivity_makes_the_profile_steeper_than_the_erfc():
    """The reason the family needed a solver: D(C) is the term the one-dimensional closed form leaves out."""
    d, hours, cs = 0.05, 1.0, 1e20
    common = dict(depth_um=10.0, window_um=5.0, lateral_um=10.0, diffusivity_um2_h=d, hours=hours, surface_cm3=cs,
                  nx=96, ny=48)
    flat = dopant_profile(exponent=0.0, background_fraction=1.0, **common)
    steep = dopant_profile(exponent=1.0, background_fraction=0.3, **common)
    z = flat.depth_um
    layer = int(np.argmin(np.abs(z - 4.0 * np.sqrt(d * hours))))
    assert _centre_column(steep)[layer] < _centre_column(flat)[layer], (
        "with D growing with C the dopant does not travel as far at the same time")


def test_a_bad_grid_is_refused_by_name():
    with pytest.raises(ValueError, match="window cannot be wider"):
        dopant_profile(window_um=5.0, lateral_um=4.0)
    with pytest.raises(ValueError, match="positive"):
        dopant_profile(depth_um=-1.0)
    with pytest.raises(ValueError, match="safety"):
        dopant_profile(safety=0.0)


# -------------------------------------------------------------------------------------------------- layered stack
def test_a_free_layer_under_a_temperature_step_carries_no_stress():
    """The exact answer for a free homogeneous layer is zero stress, and the thermal load has to integrate to it."""
    solved = layered_thermal_stress([Layer("si", 0.3e-3, **SILICON)], 100.0, width_m=10e-3, nx=16)
    scale = SILICON["young_pa"] * SILICON["cte_per_k"] * 100.0
    assert np.max(np.abs(solved.sigma_yy_pa)) / scale < 1e-8
    assert np.max(np.abs(solved.sigma_xx_pa)) / scale < 1e-8


def test_a_clamped_layer_matches_the_plane_strain_closed_form():
    """``σ = -E α ΔT / (1 - 2ν)``: the exact answer for an isotropic expansion held in every direction."""
    solved = layered_thermal_stress([Layer("si", 0.3e-3, **SILICON)], 100.0, width_m=10e-3, nx=16, clamp_all=True)
    exact = -SILICON["young_pa"] * SILICON["cte_per_k"] * 100.0 / (1.0 - 2.0 * SILICON["poisson"])
    assert solved.sigma_yy_pa.mean() == pytest.approx(exact, rel=1e-9)
    assert solved.sigma_xx_pa.mean() == pytest.approx(exact, rel=1e-9)


def test_a_joint_thinner_than_one_uniform_element_still_gets_elements():
    """The regression: a 22 um attach on an 18-row grid used to be meshed as substrate and disappear."""
    layers = [Layer("substrate", 0.6024e-3, 20e9, 0.30, 12.8e-6),
              Layer("attach", 0.0221e-3, 30e9, 0.35, 7.7e-6),
              Layer("die", 0.2889e-3, 130e9, 0.28, 2.6e-6)]
    solved = layered_thermal_stress(layers, 190.0, width_m=6.9e-3, nx=16)
    assert set(np.unique(solved.layer_of_element)) == {0, 1, 2}
    assert solved.layer_bounds_m[1] == pytest.approx(0.6024e-3, rel=1e-9)
    assert np.any(solved.y_m[solved.layer_of_element == 1] > 0.6e-3)


def test_the_windowed_peel_is_a_well_posed_target_and_the_pointwise_edge_is_not():
    """A free edge makes the peel singular: the pointwise value grows with the grid, the windowed one does not."""
    layers = [Layer("substrate", 0.6e-3, 20e9, 0.30, 12.8e-6),
              Layer("attach", 0.05e-3, 30e9, 0.35, 7.7e-6),
              Layer("die", 0.3e-3, 130e9, 0.28, 2.6e-6)]
    width = 5e-3
    pointwise, windowed = [], []
    for nx in (16, 64):
        solved = layered_thermal_stress(layers, 150.0, width_m=width, nx=nx)
        pointwise.append(abs(solved.peel_at(1, [width])[0]))
        windowed.append(abs(solved.peel_at(1, [width - 0.05e-3], smooth_m=0.1e-3)[0]))
    spread = lambda v: max(v) / min(v)                                        # noqa: E731
    assert spread(pointwise) > spread(windowed), f"pointwise {pointwise} vs windowed {windowed}"
    assert spread(windowed) < 1.3, f"the windowed value is not a target: {windowed}"
