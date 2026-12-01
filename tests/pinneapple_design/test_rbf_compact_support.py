"""#580: RBF morphing of a tessellated geometry that needs no CAD — compact support, and the Jacobian that says the
deformation stayed a body.

The acceptance of the issue is three measurable properties, and each one is a test here: the field interpolates the
control points exactly, it is exactly zero outside the support (a vertex there is bit-identical to the input, not
"almost"), and ``I + grad u`` has a positive determinant everywhere, so no element can have been turned inside out.
The fourth test drives a design space, which is what the compact kernel is for: an optimization acting on an STL that
no CAD kernel ever saw.

The geometry is a tube written as an ASCII STL in the test, because that is the input a client actually has.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pinneapple_design.geometry.morph import DesignSpace, RBFMorph, Surface, check_surface


# ------------------------------------------------------------------------------------------------- the part
def tube(radius: float = 0.05, length: float = 0.2, n: int = 24, sections: int = 8
         ) -> tuple[np.ndarray, np.ndarray]:
    """A closed tube: ``sections`` rings of ``n`` points on the wall, plus one vertex per cap."""
    phi = np.linspace(0, 2 * np.pi, n, endpoint=False)
    wall = np.array([[radius * np.cos(a), radius * np.sin(a)] for a in phi])
    V = np.array([[x, y, z] for z in np.linspace(-length / 2, length / 2, sections + 1) for x, y in wall])
    F: list[list[int]] = []
    for k in range(sections):
        for j in range(n):
            a, b = k * n + j, k * n + (j + 1) % n
            F += [[a, b, b + n], [a, b + n, a + n]]
    south, north = len(V), len(V) + 1
    V = np.vstack([V, [0.0, 0.0, -length / 2], [0.0, 0.0, length / 2]])
    for j in range(n):
        F.append([south, (j + 1) % n, j])
        F.append([north, sections * n + j, sections * n + (j + 1) % n])
    return V, np.asarray(F, dtype=np.int64)


def tube_stl(path: Path, **kwargs) -> tuple[np.ndarray, np.ndarray]:
    """The same tube as an ASCII STL (coordinates at full precision, so the reader merges its vertices back)."""
    V, F = tube(**kwargs)
    lines = ["solid tube"]
    for tri in V[F]:
        lines += ["  facet normal 0 0 0", "    outer loop"]
        lines += [f"      vertex {p[0]:.17g} {p[1]:.17g} {p[2]:.17g}" for p in tri]
        lines += ["    endloop", "  endfacet"]
    lines.append("endsolid tube")
    path.write_text("\n".join(lines))
    return V, F


def handle_of(V: np.ndarray, point=(0.05, 0.0, 0.0)) -> int:
    """The wall vertex nearest ``point``: the control point of a dent in the side of the tube."""
    return int(np.argmin(np.linalg.norm(V - np.asarray(point, dtype=float), axis=1)))


# ------------------------------------------------------------------------------------------------- acceptance
def test_the_control_point_lands_exactly_where_it_is_moved(tmp_path):
    V, _ = tube_stl(tmp_path / "tube.stl")
    surface = Surface.load(tmp_path / "tube.stl")
    assert surface.n_vertices == len(V)                              # the STL reader merged the corners back
    ctrl = handle_of(surface.reference)
    morph = RBFMorph([ctrl], kernel="wendland", support=0.06).fit(surface.reference)
    x = np.array([0.0, 0.0, 0.004])
    moved = morph.deform(x)
    assert np.allclose(moved[ctrl], surface.reference[ctrl] + x, atol=1e-12, rtol=0)


def test_nothing_outside_the_support_moves_at_all(tmp_path):
    tube_stl(tmp_path / "tube.stl")
    surface = Surface.load(tmp_path / "tube.stl")
    ctrl = handle_of(surface.reference)
    support = 0.06
    morph = RBFMorph([ctrl], kernel="wendland", support=support).fit(surface.reference)
    x = np.array([0.0, 0.0, 0.004])
    moved = morph.deform(x)
    outside = np.linalg.norm(surface.reference - surface.reference[ctrl], axis=1) >= support
    assert outside.sum() > 0.5 * surface.n_vertices                  # most of the tube is out of reach
    assert np.array_equal(moved[outside], surface.reference[outside])   # identical, not nearly so
    assert np.abs(morph.displacement(x)).max() > 1e-3                # and the part inside did move


def test_the_deformation_has_a_positive_jacobian_everywhere(tmp_path):
    tube_stl(tmp_path / "tube.stl")
    surface = Surface.load(tmp_path / "tube.stl")
    ctrl = handle_of(surface.reference)
    morph = RBFMorph([ctrl], kernel="wendland", support=0.06).fit(surface.reference)
    x = np.array([0.0, 0.0, 0.004])
    assert morph.jacobian(x).shape == (surface.n_vertices, 3, 3)
    checked = morph.invertible(x)
    assert checked["ok"] and checked["min_determinant"] > 0.0 and checked["points"] == surface.n_vertices
    # the morphed surface agrees with the field: no face turned over and the volume stays finite and positive
    report = check_surface(morph.deform(x), surface.faces, reference=(surface.reference, surface.faces),
                           max_volume_change=None, max_area_change=None)
    assert report.metrics["flipped_faces"] == 0 and report.metrics["enclosed_volume"] > 0

    # and the check is not vacuous: collapsing the tube through itself is refused, by the Jacobian and by the gate
    collapse = morph.invertible(np.array([-0.2, 0.0, 0.0]))
    assert not collapse["ok"] and collapse["non_positive"] > 0 and collapse["min_determinant"] < 0.0
    assert not check_surface(morph.deform(np.array([-0.2, 0.0, 0.0])), surface.faces,
                             reference=(surface.reference, surface.faces), max_volume_change=None,
                             max_area_change=None).ok


def test_a_compact_morphing_drives_a_design_space_over_the_stl(tmp_path):
    tube_stl(tmp_path / "tube.stl")
    surface = Surface.load(tmp_path / "tube.stl")
    morph = RBFMorph([handle_of(surface.reference)], kernel="wendland", support=0.06).fit(surface.reference)
    space = DesignSpace(morph, surface.faces, surface.reference,
                        lo=np.array([-0.01, -0.01, -0.01]), hi=np.array([0.01, 0.01, 0.01]))
    x = space.sample(8, seed=0)
    assert x.shape == (8, morph.n_parameters) and np.all(np.abs(x) <= 0.01 + 1e-12)
    assert space.check(np.zeros(space.dim)).ok
    assert all(space.check(row).metrics["flipped_faces"] == 0 for row in x)
    report = space.sample_valid(4, seed=1)
    assert report.accepted >= 1 and report.draws >= report.accepted


# ------------------------------------------------------------------------------------------------- the rest of it
def test_a_compact_kernel_needs_no_polynomial_and_takes_a_single_control_point(tmp_path):
    tube_stl(tmp_path / "tube.stl")
    surface = Surface.load(tmp_path / "tube.stl")
    ctrl = handle_of(surface.reference)
    with pytest.raises(ValueError, match="not enough"):               # the global kernels still need four centres
        RBFMorph([ctrl]).fit(surface.reference)
    single = RBFMorph([ctrl], kernel="wendland", support=0.06).fit(surface.reference)
    assert single.n_parameters == 3 and len(single.names) == 3
    with pytest.raises(ValueError, match="support"):                  # the support is asked for, never guessed
        RBFMorph([ctrl], kernel="wendland")
    with pytest.raises(ValueError, match="coincide"):                 # two control points on the same spot
        RBFMorph([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], kernel="wendland", support=0.06).fit(surface.reference)


def test_a_global_kernel_has_no_support_and_its_jacobian_is_the_rigid_one(tmp_path):
    tube_stl(tmp_path / "tube.stl")
    surface = Surface.load(tmp_path / "tube.stl")
    handles = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]
    morph = RBFMorph(handles).fit(surface.reference)
    # a translation of the handles is a translation of the field: the gradient is exactly the identity, so the
    # Jacobian of a globally supported kernel is checked against a case with a known answer
    rigid = np.tile(0.3 * np.array([0.4, -0.2, 0.7]), len(handles))
    assert np.allclose(morph.jacobian(rigid), np.eye(3), atol=1e-12)
    assert morph.invertible(rigid)["min_determinant"] == pytest.approx(1.0, rel=1e-12)
    # thin-plate spline: the displacement shrinks with distance but never reaches zero, which is the difference the
    # compact kernel is for
    assert np.abs(morph.displacement(np.array([0.0, 0.0, 0.01]))).max() > 1e-6
