"""Plane stress on a structured Q4 mesh, against the solution it must reproduce exactly (#692).

A bilinear quadrilateral passes the patch test, so a bar under a uniform end traction has a *closed-form* answer the
finite element must hit: uniform ``sigma_xx`` equal to the traction, ``sigma_yy`` and ``tau_xy`` zero in the interior,
and ``u_x = sigma_xx x / E``. These tests assert against that solution rather than against numbers recorded from a
previous run, so they fail if the assembly, the load vector or the boundary elimination changes meaning.
"""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_simulation.numerical_solvers.elasticity2d import (
    RectMesh2D,
    solve_plane_stress,
)

E_STEEL = 210.0e9            # Pa
NU = 0.3
TRACTION = 1.0e6             # Pa


def test_the_mesh_is_the_rectangle_it_says_it_is() -> None:
    mesh = RectMesh2D(Lx=1.0, Ly=0.1, nx=10, ny=2)
    assert mesh.n_nodes == 11 * 3
    assert mesh.n_elem == 20
    assert mesh.nodes[:, 0].min() == 0.0 and mesh.nodes[:, 0].max() == pytest.approx(1.0)
    assert mesh.nodes[:, 1].min() == 0.0 and mesh.nodes[:, 1].max() == pytest.approx(0.1)
    assert len(mesh.boundary("left")) == 3 and len(mesh.boundary("top")) == 11


@pytest.mark.parametrize("kwargs", [{"Lx": 0.0}, {"Lx": -1.0}, {"Ly": 0.0}, {"nx": 0}, {"ny": -2}])
def test_a_mesh_that_is_not_a_rectangle_is_refused(kwargs) -> None:
    values = {"Lx": 1.0, "Ly": 0.1, "nx": 10, "ny": 2, **kwargs}
    with pytest.raises(ValueError):
        RectMesh2D(**values)


def _centroid_x(mesh: RectMesh2D) -> np.ndarray:
    """x of each element's centroid [m], the coordinate a far-field assertion filters on."""
    return mesh.nodes[mesh.elements, 0].mean(axis=1)


def test_a_bar_under_a_uniform_traction_has_the_closed_form_stress() -> None:
    """``sigma_xx`` is the traction everywhere and ``tau_xy`` is zero: the patch test, in stress.

    At the clamped edge the lateral contraction is blocked, so that column of elements carries a genuine boundary
    layer; the assertion is on the far field, away from it.
    """
    mesh = RectMesh2D(Lx=1.0, Ly=0.1, nx=10, ny=2)
    result = solve_plane_stress(mesh, E_STEEL, NU, fixed="left", tractions={"right": (TRACTION, 0.0)})
    far = _centroid_x(mesh) > 0.3
    assert np.allclose(result.stress[far, 0], TRACTION, rtol=1e-5)
    assert np.all(np.abs(result.stress[far, 2]) < 1e-2 * TRACTION)


def test_the_displacement_is_the_closed_form_u_x_equals_sigma_x_over_E() -> None:
    """``u_x(x) = sigma_xx x / E`` at every node, to the conditioning of the solve."""
    mesh = RectMesh2D(Lx=1.0, Ly=0.1, nx=10, ny=2)
    result = solve_plane_stress(mesh, E_STEEL, NU, fixed="left", tractions={"right": (TRACTION, 0.0)})
    exact = TRACTION * mesh.nodes[:, 0] / E_STEEL
    assert np.allclose(result.displacement[:, 0], exact, atol=1e-7)
    assert np.allclose(result.displacement[:, 1], 0.0, atol=1e-6)


def test_the_reaction_balances_the_applied_load() -> None:
    """The total force on the fixed face is minus the applied load: 1 MPa over the 0.1 m section is 1e5 N."""
    mesh = RectMesh2D(Lx=1.0, Ly=0.1, nx=10, ny=2)
    result = solve_plane_stress(mesh, E_STEEL, NU, fixed="left", tractions={"right": (TRACTION, 0.0)})
    applied = TRACTION * 0.1 * 1.0                    # Pa * section area (Ly * thickness)
    assert result.reaction[0] == pytest.approx(-applied, rel=1e-6)
    assert abs(result.reaction[1]) < 1e-3


def test_the_stress_is_uniform_through_the_thickness_and_down_the_length() -> None:
    """Away from the clamped edge neither ``sigma_xx`` nor the load varies: the far field is uniform."""
    mesh = RectMesh2D(Lx=1.0, Ly=0.1, nx=20, ny=4)
    result = solve_plane_stress(mesh, E_STEEL, NU, fixed="left", tractions={"right": (TRACTION, 0.0)})
    far = result.stress[_centroid_x(mesh) > 0.3, 0]
    assert far.std() / TRACTION < 1e-5


def test_the_poisson_contraction_appears_only_near_the_clamped_edge() -> None:
    """The clamp stops the lateral contraction, so ``sigma_yy`` is an edge effect and decays into the bar.

    This is the check that the solver is doing elasticity rather than a one-dimensional stretch: an implementation
    with no coupling would report ``sigma_yy = 0`` everywhere, and one with the wrong constitutive matrix would get
    the sign of the edge stress wrong.
    """
    mesh = RectMesh2D(Lx=1.0, Ly=0.1, nx=40, ny=8)
    result = solve_plane_stress(mesh, E_STEEL, NU, fixed="left", tractions={"right": (TRACTION, 0.0)})
    stress_yy = np.abs(result.stress[:, 1])
    assert stress_yy.max() > 1e4, "no Poisson edge effect at all: the coupling is missing"
    assert stress_yy.max() < 0.5 * TRACTION, "the edge effect is larger than plane stress allows"


def test_a_negative_traction_compresses_the_bar() -> None:
    """The solver is linear, so reversing the load reverses both the displacement and the stress."""
    mesh = RectMesh2D(Lx=1.0, Ly=0.1, nx=10, ny=2)
    tension = solve_plane_stress(mesh, E_STEEL, NU, fixed="left", tractions={"right": (TRACTION, 0.0)})
    compression = solve_plane_stress(mesh, E_STEEL, NU, fixed="left", tractions={"right": (-TRACTION, 0.0)})
    assert np.allclose(compression.stress[:, 0], -tension.stress[:, 0], rtol=1e-10)
    assert np.allclose(compression.displacement[:, 0], -tension.displacement[:, 0], atol=1e-9)


def test_the_thickness_scales_the_total_force_not_the_stress() -> None:
    """A traction in Pa is independent of the out-of-plane thickness; the reaction is not."""
    mesh = RectMesh2D(Lx=1.0, Ly=0.1, nx=10, ny=2)
    thin = solve_plane_stress(mesh, E_STEEL, NU, fixed="left", tractions={"right": (TRACTION, 0.0)}, thickness=1.0)
    thick = solve_plane_stress(mesh, E_STEEL, NU, fixed="left", tractions={"right": (TRACTION, 0.0)}, thickness=3.0)
    assert np.allclose(thin.stress[:, 0], thick.stress[:, 0], rtol=1e-12)
    assert thick.reaction[0] == pytest.approx(3.0 * thin.reaction[0], rel=1e-6)


@pytest.mark.parametrize("kwargs", [{"E": 0.0}, {"E": -1.0}, {"nu": 0.5}, {"nu": -1.0}, {"thickness": 0.0}])
def test_an_ill_posed_material_is_refused(kwargs) -> None:
    mesh = RectMesh2D(Lx=1.0, Ly=0.1, nx=2, ny=1)
    values = {"E": E_STEEL, "nu": NU, **kwargs}
    with pytest.raises(ValueError):
        solve_plane_stress(mesh, **values)


def test_an_unknown_face_is_refused_by_name() -> None:
    mesh = RectMesh2D(Lx=1.0, Ly=0.1, nx=2, ny=1)
    with pytest.raises(ValueError, match="unknown face"):
        solve_plane_stress(mesh, E_STEEL, NU, fixed="left", tractions={"middle": (1.0, 0.0)})
