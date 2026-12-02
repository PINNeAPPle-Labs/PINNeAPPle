"""Procedural PDE datasets: determinism, the exact Fourier solution, and the difficulty parameterisation.

The acceptance criterion for this module is numerical, not a smoke test: the linear scenarios have to reproduce the
closed-form solution of their own PDE to 1e-10. The reference here is built independently of the module -- the
dispersion relation written out from the physical coefficient, applied to the initial condition with ``exp(L t)`` --
so a wrong sign, a wrong wavenumber or a wrong linear part in the scenario fails the test rather than matching itself.
"""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_core.errors import BadValue
from pinneapple_data.procedural import (
    SCENARIOS,
    difficulty_from_coefficients,
    extract_normalized_coefficients_from_difficulty,
    generate,
    persistence_rollout,
    rollout_metrics,
)


def exact_solution(dataset, linear_of_k):
    """``exp(L(k) t)`` applied to the initial condition: the scenario's own dispersion relation, written out here.

    The dataset's arrays put x on the last axis (the dense-volume convention), so the wavenumbers are built to match
    that order and nothing is transposed behind the test's back.
    """
    frames = dataset.fields[0]
    shape = frames.shape[2:]
    dim = len(shape)
    dx = dataset.coordinates[0][1] - dataset.coordinates[0][0]
    ks = [2 * np.pi * np.fft.fftfreq(n, dx) for n in shape[:-1]]
    ks.append(2 * np.pi * np.fft.rfftfreq(shape[-1], dx))
    k = np.meshgrid(*ks, indexing="ij", sparse=True)
    L = linear_of_k(k)
    initial = np.fft.rfftn(frames[0, 0])
    axes = tuple(range(-dim, 0))
    return np.stack([np.fft.irfftn(initial * np.exp(L * t), s=shape, axes=axes) for t in dataset.times])


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("scenario, linear", [
    ("advection", lambda k: -1j * 0.7 * k[-1]),                      # u_t + c u_x = 0, along x
    ("diffusion", lambda k: -0.05 * sum(ki ** 2 for ki in k)),       # u_t = nu lap(u)
])
def test_linear_scenarios_match_the_exact_fourier_solution(scenario, linear, dim):
    dataset = generate(scenario, seed=3, dim=dim, n=24, steps=40,
                       parameters={"c": 0.7} if scenario == "advection" else {"nu": 0.05})
    exact = exact_solution(dataset, linear)
    assert np.abs(dataset.fields[0, :, 0] - exact).max() < 1e-10


def test_the_linear_scenarios_are_exact_at_the_module_defaults():
    """Same check on the shipped defaults, which run for longer and with the stiff coefficient."""
    for scenario, linear in (("advection", lambda k: -1j * 1.0 * k[-1]),
                             ("diffusion", lambda k: -0.1 * sum(ki ** 2 for ki in k))):
        dataset = generate(scenario, seed=11)
        assert np.abs(dataset.fields[0, :, 0] - exact_solution(dataset, linear)).max() < 1e-10


@pytest.mark.parametrize("scenario", sorted(SCENARIOS))
def test_the_same_seed_gives_the_same_dataset(scenario):
    small = dict(dim=1, n=32, steps=12) if scenario not in ("ks",) else dict(n=32, steps=6)
    if scenario == "gray_scott":
        small = dict(dim=1, n=32, steps=8)
    if scenario == "swift_hohenberg":
        small = dict(dim=1, n=32, steps=12, parameters={"r": 0.2})
    first = generate(scenario, seed=7, **small)
    again = generate(scenario, seed=7, **small)
    other = generate(scenario, seed=8, **small)
    assert np.array_equal(first.fields, again.fields)
    assert np.array_equal(first.times, again.times)
    assert first.parameters == again.parameters
    assert not np.array_equal(first.fields, other.fields)          # the seed is doing something
    assert np.isfinite(first.fields).all()


def test_samples_of_one_seed_are_different_trajectories_and_still_deterministic():
    first = generate("burgers", seed=2, n=32, steps=10, n_samples=3)
    again = generate("burgers", seed=2, n=32, steps=10, n_samples=3)
    assert first.fields.shape == (3, 11, 1, 32)
    assert np.array_equal(first.fields, again.fields)
    assert not np.array_equal(first.fields[0], first.fields[1])     # a different initial condition per sample
    assert not np.array_equal(first.fields[0], first.fields[2])


def test_gray_scott_carries_two_species():
    dataset = generate("gray_scott", dim=2, n=16, steps=4)
    assert dataset.channels == ["u", "v"]
    assert dataset.fields.shape == (1, 5, 2, 16, 16)
    assert dataset.ndim == 2


def test_save_every_sets_the_time_axis_and_the_frame_count():
    dataset = generate("advection", n=16, steps=40, save_every=4)
    assert dataset.fields.shape[1] == len(dataset.times) == 11
    np.testing.assert_allclose(np.diff(dataset.times), 4 * dataset.dt, rtol=1e-12)


def test_difficulty_inverts_to_the_coefficient_and_back():
    """gamma_j = a_j dt (N/L)^j 2^(j-1) D, written out here from the definition rather than from the module."""
    n, length, dt, dim = 64, 2 * np.pi, 0.01, 2
    for a, order in ((0.1, 2), (0.3, 1), (0.02, 4)):
        gamma = a * dt * (n / length) ** order * 2 ** (order - 1) * dim
        got = difficulty_from_coefficients(a, n=n, length=length, dt=dt, dim=dim, orders=(order,))
        assert got[0] == pytest.approx(gamma, rel=1e-12)
        back = extract_normalized_coefficients_from_difficulty(got, n=n, length=length, dt=dt, dim=dim,
                                                               orders=(order,))
        assert back[0] == pytest.approx(a, rel=1e-12)


def test_resolution_does_not_change_the_difficulty_of_the_same_problem():
    """The point of the normalisation: halve dt and double N, the run is the same problem."""
    gamma = difficulty_from_coefficients(0.1, n=64, length=2 * np.pi, dt=0.01, dim=1, orders=(2,))
    coarser = extract_normalized_coefficients_from_difficulty(gamma, n=32, length=2 * np.pi, dt=0.02, dim=1,
                                                             orders=(2,))
    # a_j dt / L^j is unchanged under (N -> N/2, dt -> dt/2): gamma is the invariant.
    assert difficulty_from_coefficients(coarser, n=32, length=2 * np.pi, dt=0.02, dim=1, orders=(2,))[0] == \
        pytest.approx(gamma[0], rel=1e-12)


def test_a_difficulty_sets_the_coefficient_of_the_scenario():
    gamma = difficulty_from_coefficients(0.05, n=32, length=2 * np.pi, dt=0.01, dim=1, orders=(2,))
    dataset = generate("diffusion", n=32, dt=0.01, steps=10, difficulty=float(gamma[0]))
    assert dataset.parameters["nu"] == pytest.approx(0.05, rel=1e-12)
    np.testing.assert_allclose(dataset.difficulty, gamma, rtol=1e-12)


@pytest.mark.parametrize("bad", [
    dict(scenario="not_a_pde"),
    dict(scenario="kdv", dim=2),
    dict(scenario="swift_hohenberg", difficulty=0.5),
])
def test_a_request_that_cannot_be_built_says_why(bad):
    with pytest.raises(BadValue):
        generate(bad.pop("scenario"), **bad)


def test_an_order_below_one_is_refused():
    with pytest.raises(BadValue, match="orders start at 1"):
        extract_normalized_coefficients_from_difficulty(1.0, n=16, length=1.0, dt=0.1, dim=1, orders=(0,))


def test_rollout_curves_are_flat_for_a_perfect_prediction_and_grow_under_persistence():
    dataset = generate("advection", seed=5, n=32, dt=0.01, steps=30, parameters={"c": 1.0})
    pred, target = persistence_rollout(dataset)
    assert pred.shape == target.shape == (1, 30, 1, 32)
    curve = rollout_metrics(pred, target, ndim=1)
    assert curve["nrmse"].shape == curve["vrmse"].shape == (30,)
    assert curve["nrmse"][0] < curve["nrmse"][-1]            # the field keeps translating away from where it was
    zero = rollout_metrics(target, target, ndim=1)
    assert np.all(zero["nrmse"] == 0) and np.all(zero["vrmse"] == 0)


def test_persistence_rollout_horizon_is_checked():
    dataset = generate("advection", n=16, steps=8)
    pred, target = persistence_rollout(dataset, horizon=3)
    assert pred.shape == target.shape == (1, 3, 1, 16)
    np.testing.assert_array_equal(target[:, 2], dataset.fields[:, 3])    # lead 3 from the start of the trajectory
    with pytest.raises(BadValue, match="horizon"):
        persistence_rollout(dataset, horizon=99)


def test_a_dataset_reports_its_shape_in_the_dense_volume_convention():
    dataset = generate("diffusion", dim=3, n=8, steps=4)
    frames, times = dataset.sample()
    assert frames.shape == (5, 1, 8, 8, 8)                   # (T, C, z, y, x)
    assert len(times) == 5 and dataset.ndim == 3
    assert [len(c) for c in dataset.coordinates] == [8, 8, 8]
    assert dataset.equation.startswith("u_t = nu lap(u)")
