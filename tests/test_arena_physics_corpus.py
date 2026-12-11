"""The physics corpus: each family is checked against the identity that makes it usable as a reference.

An exact solution is only a reference if it is the exact solution of the problem the family claims to solve. Each
test below is one of those identities, evaluated numerically on the closed form rather than compared against a stored
array — a stored array would only prove the code still produces what it produced before, which is not the property a
benchmark needs.

* the flow's velocity is tangent to the wall and its net flux through a closed contour is zero (continuity, and the
  body is a body);
* the circulation is the one the Kutta condition asks for, so the trailing edge is a stagnation point and not a
  singularity;
* both conduction fields are harmonic away from their sources, and satisfy their boundary conditions exactly;
* the flux around a line source is its strength.
"""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_arena.fieldbench.physics_corpus import (
    FAMILIES,
    _joukowski,
    _slab_solve,
    _sources_solve,
    _wing_solve,
    build_family,
    evaluate_on_grid,
    family,
)

WING = {"camber": 0.06, "thickness": 0.08, "speed": 40.0}
WING_CONDITION = {"aoa": 5.0, "speed": 40.0}
SLAB = {"aspect": 1.5, "mode": 2, "conductivity": 120.0, "amplitude": 100.0}
SLAB_CONDITION = {"top_scale": 1.6, "amplitude": 100.0, "conductivity": 120.0}
SOURCES = {"positions": np.array([[0.0, 0.0], [0.5, 0.5], [-0.4, 0.3]]),
           "strengths": np.array([1.0, 0.7, -0.9]), "conductivity": 12.0}
SOURCES_CONDITION = {"gradient": 0.4, "conductivity": 12.0}


def test_the_family_table_is_complete():
    for name, spec in FAMILIES.items():
        assert spec.name == name
        assert spec.fields and spec.units and spec.design and spec.shape
        assert set(spec.fields) <= set(spec.units), f"{name} declares a field with no unit"
        assert family(name) is spec
    with pytest.raises(KeyError, match="unknown physics family"):
        family("cavitation")


def test_the_flow_is_tangent_to_the_wall():
    """A potential flow around a body has no normal component on its surface — to machine precision, or the reference
    is wrong and every score against it is meaningless."""
    centre, radius, _ = _joukowski(WING)
    theta = np.linspace(0.02, 2 * np.pi - 0.02, 400)
    delta = 1e-5
    zeta = centre + radius * np.exp(1j * theta)
    ahead = centre + radius * np.exp(1j * (theta + delta))
    behind = centre + radius * np.exp(1j * (theta - delta))
    mapped = zeta + 1 / zeta
    tangent = (ahead + 1 / ahead) - (behind + 1 / behind)
    normal = 1j * tangent / np.abs(tangent)
    points = np.stack([mapped.real, mapped.imag, np.zeros_like(mapped.real)], axis=-1)
    velocity = _wing_solve(WING, WING_CONDITION, points)
    normal_velocity = velocity[:, 0] * normal.real + velocity[:, 1] * normal.imag
    assert np.abs(normal_velocity).max() / WING["speed"] < 1e-8


def test_the_flow_has_no_net_mass_flux():
    """Continuity through a closed contour around the profile: what enters leaves. The body is a body."""
    centre, radius, _ = _joukowski(WING)
    theta = np.linspace(0.0, 2 * np.pi, 720, endpoint=False)
    zeta = centre + 1.5 * radius * np.exp(1j * theta)
    mapped = zeta + 1 / zeta
    derivative = 1 - 1 / zeta ** 2
    normal = derivative * np.exp(1j * theta)
    normal = normal / np.abs(normal)
    element = np.abs(derivative) * 1.5 * radius * (2 * np.pi / 720)
    points = np.stack([mapped.real, mapped.imag, np.zeros_like(mapped.real)], axis=-1)
    velocity = _wing_solve(WING, WING_CONDITION, points)
    flux = (velocity[:, 0] * normal.real + velocity[:, 1] * normal.imag) * element
    assert abs(flux.sum()) / (WING["speed"] * radius) < 1e-8


def test_the_trailing_edge_is_a_stagnation_point():
    """The Kutta condition is what makes the circulation the physical one; without it the sharp edge is singular."""
    theta = 1e-3 * np.exp(1j * np.linspace(0.0, 2 * np.pi, 50))
    zeta = 1.0 + theta
    mapped = zeta + 1 / zeta
    points = np.stack([mapped.real, mapped.imag, np.zeros_like(mapped.real)], axis=-1)
    velocity = _wing_solve(WING, WING_CONDITION, points)
    speed = np.hypot(velocity[:, 0], velocity[:, 1]).max()
    assert speed / WING["speed"] < 1.05


def test_the_conduction_fields_are_harmonic_away_from_their_sources():
    """A harmonic field's discrete Laplacian goes to zero as ``h**2``; the ratio between two steps proves exactness.

    Comparing the residual to a tolerance only says "small"; comparing it at ``h`` and ``h/2`` says *why* it is small
    — a closed form whose discrete Laplacian falls by four when the step halves is the exact solution, and a formula
    that is merely close would converge to its error instead.
    """
    step = 4e-3

    def residual(solver, geometry, condition, point):
        values = {(dx, dy): solver(geometry, condition, np.array([[point[0] + dx, point[1] + dy, 0.0]]))[0, 0]
                  for dx, dy in ((0, 0), (step, 0), (-step, 0), (0, step), (0, -step))}
        laplacian = (values[(step, 0)] - 2 * values[(0, 0)] + values[(-step, 0)]) / step ** 2
        laplacian += (values[(0, step)] - 2 * values[(0, 0)] + values[(0, -step)]) / step ** 2
        return abs(laplacian)

    for solver, geometry, condition, point in ((_slab_solve, SLAB, SLAB_CONDITION, (0.37, 0.41)),
                                               (_sources_solve, SOURCES, SOURCES_CONDITION, (0.1, 0.3))):
        coarse = residual(solver, geometry, condition, point)
        step = step / 2
        fine = residual(solver, geometry, condition, point)
        assert 2.5 < coarse / fine < 6.5, f"the Laplacian did not converge as h^2 ({coarse:.3e} -> {fine:.3e})"


def test_the_slab_satisfies_its_boundary_conditions():
    length, height = 1.0, 1.0 / SLAB["aspect"]
    wall = np.linspace(0.0, length, 64)
    for points in (np.stack([wall, np.zeros_like(wall), np.zeros_like(wall)], -1),
                   np.stack([np.zeros_like(wall), np.linspace(0.0, height, 64), np.zeros_like(wall)], -1),
                   np.stack([np.full_like(wall, length), np.linspace(0.0, height, 64), np.zeros_like(wall)], -1)):
        assert np.abs(_slab_solve(SLAB, SLAB_CONDITION, points)[:, 0]).max() < 1e-9
    top = np.stack([wall, np.full_like(wall, height), np.zeros_like(wall)], -1)
    expected = SLAB_CONDITION["amplitude"] * SLAB_CONDITION["top_scale"] * np.sin(SLAB["mode"] * np.pi * wall / length)
    assert np.abs(_slab_solve(SLAB, SLAB_CONDITION, top)[:, 0] - expected).max() < 1e-9


def test_the_flux_around_a_line_source_is_its_strength():
    """Gauss on the conduction field: the heat leaving a closed loop around a source is minus its strength.

    The sign is the convention of the field, not a detail: ``T`` grows towards a positive source, so the flux
    ``-k grad T`` points *into* it, and a loop around it sheds ``-q``.
    """
    theta = np.linspace(0.0, 2 * np.pi, 720, endpoint=False)
    points = np.stack([0.2 * np.cos(theta), 0.2 * np.sin(theta), np.zeros_like(theta)], axis=-1)
    flux = _sources_solve(SOURCES, SOURCES_CONDITION, points)[:, 1:]
    radial = flux[:, 0] * np.cos(theta) + flux[:, 1] * np.sin(theta)
    assert abs(radial.sum() * 0.2 * 2 * np.pi / 720 + SOURCES["strengths"][0]) < 1e-6


@pytest.mark.parametrize("name", sorted(FAMILIES))
def test_a_family_splits_by_geometry_and_holds_a_condition_out(name):
    """The two protocol properties that make a held-out number mean something, checked on the data as built."""
    dataset = build_family(name, n_geometries=12, n_conditions=4)
    assert set(dataset.splits) == {"train", "val", "test", "test_extrapolation"}
    geometry_of = {s.id: s.meta["geometry_id"] for s in dataset.samples}
    condition_of = {s.id: int(s.id.rsplit("-c", 1)[1]) for s in dataset.samples}
    where: dict[str, set[str]] = {}
    for split, ids in dataset.splits.items():
        for sample_id in ids:
            where.setdefault(geometry_of[sample_id], set()).add(split)
    # no geometry is on both sides of the fitting/scoring line, and train and val are disjoint as well
    for geometry, splits in where.items():
        fitted = splits & {"train", "val"}
        assert len(fitted) <= 1, f"{geometry} is in {fitted}"
        assert not (fitted and splits & {"test", "test_extrapolation"}), f"{geometry} leaks across the split"
    # no training or validation case carries the condition that is scored as extrapolation
    held_out = {condition_of[i] for i in dataset.splits["test_extrapolation"]}
    assert len(held_out) == 1
    assert not (held_out & {condition_of[i] for i in dataset.splits["train"] + dataset.splits["val"]})
    assert not (held_out & {condition_of[i] for i in dataset.splits["test"]})
    assert dataset.splits["train"] and dataset.splits["test"] and dataset.splits["test_extrapolation"]


@pytest.mark.parametrize("name", sorted(FAMILIES))
def test_the_design_vector_carries_every_readable_condition(name):
    """A parameter that scales the field must be readable, or the reference is ambiguous and no model can win."""
    dataset = build_family(name, n_geometries=3, n_conditions=2)
    spec = family(name)
    sample = dataset[dataset.splits["train"][0]]
    assert sample.extra is not None
    assert sample.extra.shape == (sample.n_points, len(spec.design))
    assert np.allclose(sample.extra, sample.extra[0])                 # broadcast over the nodes, as the contract says


@pytest.mark.parametrize("name", sorted(FAMILIES))
def test_every_field_is_finite_and_the_grid_is_a_different_point_set(name):
    spec = family(name)
    rng = np.random.default_rng(0)
    geometry = spec.draw(rng)
    condition = spec.conditions(geometry, 0)
    case = spec.points(geometry, np.random.default_rng(1), "case")
    grid, values = evaluate_on_grid(name, geometry, condition)
    assert np.isfinite(spec.solve(geometry, condition, case)).all()
    assert np.isfinite(values).all()
    assert values.shape == (len(grid), len(spec.fields))
    assert not np.allclose(np.sort(grid[:, 0])[: len(case)], np.sort(case[:, 0]))
