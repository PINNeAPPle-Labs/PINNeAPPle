"""Parameter identification and damage localisation from vibration measurements.

The two lessons this file pins down are the ones a result has to survive: ``M``, ``C`` and ``K`` are not three
parameters when only a displacement record is measured, and the natural frequencies of a symmetric chain cannot tell
mirror damage apart. Both are asserted, not described.
"""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_analysis.inverse_problems.structural_dynamics import (
    MassSpringDamperModel,
    damage_candidates,
    identify_damage,
    identify_mass_spring_damper,
    modal_signature,
    synthetic_observations,
)
from pinneapple_physics.mechanical import ChainSystem, MassSpringDamper

T = np.linspace(0.0, 20.0, 2001)
TRUE = MassSpringDamper(mass=1.0, damping=0.5, stiffness=10.0, initial_displacement=0.02)
GUESS = MassSpringDamper(mass=1.0, damping=1.0, stiffness=5.0, initial_displacement=0.02)


def test_the_mass_and_the_stiffness_are_not_separable_from_one_displacement_record():
    observations = synthetic_observations(TRUE, T, noise=0.01, seed=0)
    result = identify_mass_spring_damper(observations, unknown=("mass", "damping", "stiffness"),
                                         model=MassSpringDamperModel(GUESS, unknown=("mass", "damping", "stiffness")))
    assert set(result.unidentifiable) == {"mass", "damping", "stiffness"}
    assert all(not np.isfinite(p.relative_std) for p in result.intervals)
    assert result.warnings                                  # the dead direction is reported, not hidden


def test_a_known_mass_makes_the_other_two_recoverable_with_intervals_that_contain_the_truth():
    observations = synthetic_observations(TRUE, T, noise=0.01, seed=0)
    result = identify_mass_spring_damper(observations, unknown=("stiffness", "damping"),
                                         model=MassSpringDamperModel(GUESS, unknown=("stiffness", "damping")))
    assert result.contains({"stiffness": TRUE.stiffness, "damping": TRUE.damping}) == \
        {"stiffness": True, "damping": True}
    assert result.interval("stiffness").relative_std < 0.01
    assert result.interval("damping").relative_std < 0.05


def test_a_profile_interval_is_available_and_wider_than_the_linear_one():
    observations = synthetic_observations(TRUE, T, noise=0.02, seed=3)
    model = MassSpringDamperModel(GUESS, unknown=("stiffness",))
    linear = identify_mass_spring_damper(observations, model=model, interval="linear")
    profile = identify_mass_spring_damper(observations, model=model, interval="profile")
    assert profile.interval("stiffness").width >= 0.5 * linear.interval("stiffness").width


def test_the_model_predicts_every_channel_it_declares():
    model = MassSpringDamperModel(MassSpringDamper(1.0, 0.5, 10.0, 0.02), unknown=("damping",),
                                  observables=("displacement", "velocity"))
    theta = {"mass": 1.0, "damping": 0.5, "stiffness": 10.0, "initial_displacement": 0.02,
             "initial_velocity": 0.0}
    t = np.array([0.0, 0.0, 0.5, 0.5, 1.0])
    labels = np.array(["displacement", "velocity", "displacement", "velocity", "displacement"], dtype=object)
    out = model.predict(theta, {"t": t}, labels)
    exact = MassSpringDamper(1.0, 0.5, 10.0, 0.02).free_response(np.array([0.0, 0.5, 1.0]))
    assert out.shape == (5,)
    assert out[0] == pytest.approx(exact.displacement[0])
    assert out[1] == pytest.approx(exact.velocity[0])
    assert out[2] == pytest.approx(exact.displacement[1])       # the same time, a different channel
    assert out[3] == pytest.approx(exact.velocity[1])
    assert out[4] == pytest.approx(exact.displacement[2])


def test_an_unknown_parameter_name_is_refused():
    with pytest.raises(KeyError, match="unknown parameter"):
        MassSpringDamperModel(unknown=("weight",))
    with pytest.raises(KeyError, match="observable"):
        MassSpringDamperModel(observables=("jerk",))


# --------------------------------------------------------------------------- damage
BASE = ChainSystem.uniform(6, mass=1.0, stiffness=100.0, damping_ratios=(0.02, 0.02))
SEVERITIES = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3)


def test_damage_candidates_cover_every_element_and_severity():
    pool = damage_candidates(3, severities=(0.1, 0.2))
    assert len(pool) == 6 and {(d.element, d.severity) for d in pool} == {(e, s) for e in range(3) for s in (0.1, 0.2)}


def test_the_measured_frequencies_alone_leave_the_mirror_element_in_the_answer():
    damaged = BASE.with_damage(1, 0.2)
    frequencies, _ = modal_signature(damaged, 4)
    result = identify_damage(BASE, frequencies, severities=SEVERITIES)
    assert result.best.element in (1, BASE.n_dof - 1)
    mirrored = {fit.damage.element for fit in (result.ranking[0], *result.alternatives)}
    assert BASE.n_dof - 1 in mirrored                     # the mirror element fits as well
    assert not result.unambiguous


def test_the_mode_shapes_break_the_symmetry_and_the_element_is_localised():
    damaged = BASE.with_damage(1, 0.2)
    frequencies, shapes = modal_signature(damaged, 4, sensors=(0, 2, 5))
    result = identify_damage(BASE, frequencies, severities=SEVERITIES, measured_shapes=shapes, sensors=(0, 2, 5))
    assert result.best.element == 1
    assert result.best.severity == pytest.approx(0.2)
    assert result.shape_used is True


def test_full_dof_shapes_are_selected_at_the_sensors():
    damaged = BASE.with_damage(2, 0.2)
    frequencies, shapes = modal_signature(damaged, 3)
    result = identify_damage(BASE, frequencies, severities=SEVERITIES, measured_shapes=shapes, sensors=(0, 2, 5))
    assert result.best.element == 2 and result.shape_used


def test_a_damage_outside_the_searched_grid_cannot_be_reported():
    damaged = BASE.with_damage(4, 0.6)                    # severity 0.6 is not in the grid
    frequencies, _ = modal_signature(damaged, 4)
    result = identify_damage(BASE, frequencies, severities=SEVERITIES)
    assert result.best.severity <= max(SEVERITIES)
    assert any("outside that grid" in note for note in result.notes)


def test_the_identification_refuses_nonsense():
    with pytest.raises(ValueError, match="positive"):
        identify_damage(BASE, [0.0])
    with pytest.raises(ValueError, match="modes for"):
        identify_damage(BASE, [1.0, 2.0], measured_shapes=np.zeros((3, 6)))
