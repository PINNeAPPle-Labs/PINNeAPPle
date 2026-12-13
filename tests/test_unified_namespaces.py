"""The unified namespaces are doors onto the existing engines, not copies of them.

The test that matters is identity, not availability: if ``pp.mesh.Mesh`` were a second class with
the same name, every ``isinstance`` check inside the solvers would quietly fail for a user who
built their mesh through the public namespace. So each export is asserted to be the *same object*
as the one in the package that owns it, and one real use of each is exercised.

The last group pins the one decision the facade had to make: ``domain`` names two different
concepts in this library — the region you mesh and the axes-with-units record of a system — and
they are deliberately not the same object.
"""
from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

import pinneapple as pp


def test_domain_is_the_core_region():
    from pinneapple_core.domain import Domain

    assert pp.domain.Domain is Domain

    region = pp.domain.Domain([0.0, 0.0], [1.0, 1.0])
    assert region.contains([0.5, 0.5])
    assert region.volume() == pytest.approx(1.0)
    points = region.sample_interior(64, seed=0)
    assert points.shape == (64, 2)
    assert region.contains(points).all()


def test_geometry_is_the_core_shape_with_named_boundaries():
    from pinneapple_core.geometry import Geometry

    assert pp.geometry.Geometry is Geometry

    geometry = pp.geometry.Geometry(
        pp.domain.Domain([0.0, 0.0], [1.0, 1.0]),
        boundaries={"left": lambda P: P[:, 0] < 1e-9, "right": lambda P: P[:, 0] > 1.0 - 1e-9},
    )
    assert geometry.tag(np.array([[0.0, 0.5], [1.0, 0.5], [0.5, 0.5]]))[0] == "left"


def test_the_primitives_are_the_design_layer_ones():
    from pinneapple_design.geometry import CSGCircle, CSGDifference, CSGRectangle

    assert pp.geometry.CSGRectangle is CSGRectangle
    assert pp.geometry.CSGCircle is CSGCircle
    assert pp.geometry.CSGDifference is CSGDifference

    plate_with_hole = CSGDifference(CSGRectangle(0.0, 1.0, 0.0, 1.0), CSGCircle(0.5, 0.5, 0.1))
    assert plate_with_hole is not None


def test_mesh_is_the_core_container_and_the_mesher_is_the_one_that_writes_files():
    from pinneapple_core.mesh import Mesh
    from pinneapple_design.geometry.mesh.generate import generate_mesh

    assert pp.mesh.Mesh is Mesh
    assert pp.mesh.generate_mesh is generate_mesh

    # a 1-D simplex mesh: two cells, exact gradient of a linear field
    mesh = pp.mesh.Mesh(points=np.array([0.0, 0.5, 1.0])[:, None], cells=np.array([[0, 1], [1, 2]]))
    u = mesh.points[:, 0] ** 2
    assert mesh.interpolate(u, np.array([[0.25]]))[0] == pytest.approx(0.125, rel=1e-6)


def test_problem_is_the_ontology():
    from pinneapple_core.ontology import Material, PhysicalSystem

    assert pp.problem.PhysicalSystem is PhysicalSystem
    assert pp.problem.Material is Material

    case = pp.problem.PhysicalSystem(
        name="plate, forced convection",
        domain=pp.problem.Domain(axes=[pp.problem.Axis(name="x", unit="m", bounds=(0.0, 1.0))]),
        fields=[pp.problem.Field(name="T", unit="K", axes=["x"], role="solution")],
        materials=[pp.problem.Material(name="steel", properties={"k": 45.0}, units={"k": "W/(m*K)"})],
    )
    assert case.name == "plate, forced convection"
    assert case.fields[0].unit == "K"
    assert case.materials[0].units["k"] == "W/(m*K)"


def test_a_material_property_without_a_unit_is_refused():
    """A number whose unit is a guess is exactly what the ontology exists to prevent."""
    with pytest.raises(ValidationError) as error:
        pp.problem.Material(name="steel", properties={"k": 45.0})
    assert "without a unit" in str(error.value)


def test_the_ontology_refuses_a_misspelled_key_instead_of_ignoring_it():
    """``extra="forbid"`` is the whole reason the ontology is the definition and not a suggestion."""
    with pytest.raises(ValidationError):
        pp.problem.Material(name="steel", propertys={"k": 45.0}, units={"k": "W/(m*K)"})


def test_the_two_meanings_of_domain_are_different_objects():
    from pinneapple_core.domain import Domain as Region
    from pinneapple_core.ontology import Domain as Axes

    assert pp.domain.Domain is Region
    assert pp.problem.Domain is Axes
    assert pp.domain.Domain is not pp.problem.Domain


@pytest.mark.parametrize("namespace", ["domain", "geometry", "mesh", "problem"])
def test_an_unknown_attribute_raises_rather_than_resolving(namespace):
    """The lazy ``__getattr__`` must not turn every typo into a ``None``."""
    module = getattr(pp, namespace)
    with pytest.raises(AttributeError):
        _ = module.ThisDoesNotExist


@pytest.mark.parametrize("namespace", ["domain", "geometry", "mesh", "problem"])
def test_the_namespace_advertises_everything_it_exports(namespace):
    module = getattr(pp, namespace)
    for name in module.__all__:
        assert getattr(module, name) is not None, f"{namespace}.{name}"


def test_the_pre_flight_check_is_reachable_from_the_problem_namespace():
    """The spec is the thing that goes wrong, so the check belongs where the spec is."""
    from pinneapple_physics.pde_environment.spec import PDETermSpec, ProblemSpec

    spec = ProblemSpec(name="broken", dim=3, coords=("x", "y"), fields=("u",),
                       pde=PDETermSpec(kind="poisson", fields=("u",), coords=("x", "y")))
    assert "dim-vs-coords" in {f.code for f in pp.problem.check(spec)}
    with pytest.raises(pp.problem.InconsistentProblem):
        pp.problem.require_consistent(spec)
