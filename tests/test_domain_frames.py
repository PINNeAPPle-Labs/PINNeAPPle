"""Coordinate systems and subdomain interfaces: the two things declared about a region, not regions."""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_core.coordinate_systems import KINDS, CoordinateSystem
from pinneapple_core.interfaces import Interface, check


# -- coordinate systems ------------------------------------------------------
def test_an_unknown_frame_is_refused_rather_than_guessed():
    with pytest.raises(ValueError, match="kind must be one of"):
        CoordinateSystem("parabolic")


def test_a_frame_needs_a_name_so_two_of_them_can_be_told_apart():
    with pytest.raises(ValueError, match="needs a name"):
        CoordinateSystem("cartesian", name="")


def test_the_origin_has_three_components():
    with pytest.raises(ValueError, match="three components"):
        CoordinateSystem("cartesian", origin=[0.0, 0.0])


def test_each_frame_names_its_coordinates_in_the_order_the_arrays_use():
    assert CoordinateSystem.cartesian().coordinates == ("x", "y", "z")
    assert CoordinateSystem.cylindrical().coordinates == ("r", "theta", "z")
    assert CoordinateSystem.spherical().coordinates == ("r", "theta", "phi")


def test_the_three_frames_are_three_dimensional():
    assert all(CoordinateSystem(kind).dim == 3 for kind in KINDS)


def test_cylindrical_to_cartesian_is_the_textbook_conversion():
    got = CoordinateSystem.cylindrical().to_cartesian([[2.0, np.pi / 2, 3.0]])
    assert np.allclose(got, [[0.0, 2.0, 3.0]], atol=1e-12)


def test_spherical_to_cartesian_is_the_textbook_conversion():
    got = CoordinateSystem.spherical().to_cartesian([[1.0, np.pi / 2, 0.0]])
    assert np.allclose(got, [[1.0, 0.0, 0.0]], atol=1e-12)


@pytest.mark.parametrize("kind", ["cartesian", "cylindrical", "spherical"])
def test_a_roundtrip_through_cartesian_returns_the_point(kind):
    system = CoordinateSystem(kind, origin=[1.0, -2.0, 0.5])
    point = np.array([[1.5, 0.7, 0.3]]) if kind != "spherical" else np.array([[1.5, 0.7, 0.3]])
    back = system.from_cartesian(system.to_cartesian(point))
    assert np.allclose(back, point, atol=1e-10)


def test_the_cylindrical_scale_factors_are_one_r_one():
    assert np.allclose(CoordinateSystem.cylindrical().scale_factors([2.0, 0.0, 0.0]), [1.0, 2.0, 1.0])


def test_the_spherical_scale_factors_are_one_r_r_sin_theta():
    r, theta = 3.0, np.pi / 6
    got = CoordinateSystem.spherical().scale_factors([r, theta, 0.0])
    assert np.allclose(got, [1.0, r, r * np.sin(theta)])


def test_the_cartesian_scale_factors_are_all_one_wherever_you_are():
    system = CoordinateSystem.cartesian()
    assert np.allclose(system.scale_factors([5.0, -3.0, 100.0]), [1.0, 1.0, 1.0])


def test_the_volume_element_is_the_product_of_the_scale_factors():
    assert CoordinateSystem.cylindrical().jacobian_determinant([2.5, 0.0, 0.0]) == pytest.approx(2.5)
    assert CoordinateSystem.cartesian().jacobian_determinant([9.0, 9.0, 9.0]) == pytest.approx(1.0)


def test_a_negative_radius_is_refused_because_it_names_no_point():
    with pytest.raises(ValueError, match="radius cannot be negative"):
        CoordinateSystem.cylindrical().scale_factors([-1.0, 0.0, 0.0])


def test_a_point_of_the_wrong_length_is_refused():
    with pytest.raises(ValueError, match="must have shape"):
        CoordinateSystem.spherical().to_cartesian([[1.0, 2.0]])


def test_two_frames_are_equal_when_their_kind_name_and_origin_agree():
    a = CoordinateSystem.cylindrical(name="pipe")
    b = CoordinateSystem.cylindrical(name="pipe")
    assert a == b
    assert len({a, b}) == 1
    assert a != CoordinateSystem.cylindrical(name="duct")


# -- interfaces --------------------------------------------------------------
def test_an_interface_joining_a_subdomain_to_itself_is_refused():
    with pytest.raises(ValueError, match="two different subdomains"):
        Interface("solid", "solid", fields=("T",))


def test_an_interface_that_exchanges_nothing_is_refused():
    with pytest.raises(ValueError, match="at least one field"):
        Interface("fluid", "solid", fields=())


def test_an_unknown_condition_kind_is_refused():
    with pytest.raises(ValueError, match="kind must be one of"):
        Interface("fluid", "solid", fields=("T",), kind="magic")


def test_a_tag_on_a_side_that_is_not_in_the_interface_is_refused():
    with pytest.raises(ValueError, match="not a side of this interface"):
        Interface("fluid", "solid", fields=("T",), tags={"air": "wall"})


def test_the_far_side_can_be_asked_for_by_name():
    interface = Interface("fluid", "solid", fields=("T",))
    assert interface.other("fluid") == "solid"
    assert interface.other("solid") == "fluid"
    with pytest.raises(KeyError, match="not a side"):
        interface.other("air")


def test_an_interface_describes_itself_with_its_tags():
    interface = Interface("fluid", "solid", fields=("T",), kind="flux", tags={"fluid": "wall"})
    assert interface.describe() == "fluid <-> solid over T (flux; fluid:wall)"


def test_check_reports_an_interface_naming_a_subdomain_the_problem_does_not_have():
    problems = check([Interface("fluid", "solid", fields=("T",))], ["fluid"])
    assert len(problems) == 1
    assert "solid" in problems[0] and "does not declare" in problems[0]


def test_check_reports_two_conditions_for_one_field_on_one_surface():
    interfaces = [
        Interface("fluid", "solid", fields=("T",), kind="flux"),
        Interface("solid", "fluid", fields=("T",), kind="flux"),
    ]
    problems = check(interfaces, ["fluid", "solid"])
    assert len(problems) == 1
    assert "twice" in problems[0]


def test_check_accepts_two_conditions_of_different_kinds_on_one_surface():
    interfaces = [
        Interface("fluid", "solid", fields=("T",), kind="flux"),
        Interface("fluid", "solid", fields=("u",), kind="continuity"),
    ]
    assert check(interfaces, ["fluid", "solid"]) == []


def test_check_is_silent_for_a_consistent_set():
    interfaces = [
        Interface("fluid", "solid", fields=("T", "u"), kind="flux"),
        Interface("solid", "core", fields=("T",), kind="continuity"),
    ]
    assert check(interfaces, ["fluid", "solid", "core"]) == []


# -- the namespace -----------------------------------------------------------
def test_the_namespace_reaches_the_two_declarations():
    import pinneapple as pp

    assert pp.domain.CoordinateSystem is CoordinateSystem
    assert pp.domain.Interface is Interface
    assert pp.domain.CoordinateSystem.cylindrical().scale_factors([2.0, 0.0, 0.0])[1] == pytest.approx(2.0)


# -- one region, three consumers ---------------------------------------------
def test_one_domain_object_feeds_the_mesh_the_sampling_and_the_problem_spec():
    """The point of a single region object: the mesher, the sampler and the spec all read the same one.

    Before this, a mesh was built from ``lo``/``hi`` floats, collocation points came from a sampler that
    took its own bounds, and the problem spec carried a third copy in the ontology. Three copies of the
    same two numbers is three chances for them to disagree.
    """
    import pinneapple as pp
    from pinneapple_core.mesh import Mesh

    region = pp.domain.Domain.interval(0.0, 2.0)

    # 1. the mesher reads the region, not a second pair of bounds
    mesh = Mesh.interval(float(region.lo[0]), float(region.hi[0]), 8)
    assert mesh.n_cells == 8
    assert mesh.volume == pytest.approx(region.volume())

    # 2. the sampler reads the same region, and every point is inside it
    points = region.sample_interior(64, seed=0)
    assert points.shape == (64, 1)
    assert region.contains(points).all()

    # 3. the problem spec declares the same region, in the ontology's own terms
    spec = pp.problem.Domain(name="rod", axes=[pp.problem.Axis(name="x", unit="m", bounds=(0.0, 2.0))])
    assert spec.axes[0].bounds[1] == pytest.approx(float(region.hi[0]))
    assert spec.axes[0].bounds[0] == pytest.approx(float(region.lo[0]))
