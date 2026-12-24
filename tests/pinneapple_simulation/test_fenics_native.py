"""Contract tests and genuine DOLFINx manufactured solutions for the typed workflow."""
from dataclasses import replace
from importlib.util import find_spec

import numpy as np
import pytest

from pinneapple_simulation.external_solvers.fenics import (
    AffineConductivity,
    FenicsBoxMesh,
    FenicsElasticBoundary,
    FenicsElasticityProblem,
    FenicsLinearOptions,
    FenicsScalarBoundary,
    FenicsScalarProblem,
    FenicsTaggedMesh,
    FenicsTimeGrid,
    PolynomialTerm,
    ScalarPolynomial,
    solve_native,
)

native = pytest.mark.skipif(find_spec("dolfinx") is None, reason="DOLFINx runtime not installed")


def poly(*terms):
    return ScalarPolynomial(tuple(PolynomialTerm(*term) for term in terms))


@pytest.mark.parametrize("kwargs", [
    {"bounds": ((0, 0), (0, 1))},
    {"subdivisions": (1.6, 2)},
    {"subdivisions": (2,)},
    {"cell": "tetra4"},
])
def test_bad_box_mesh(kwargs):
    with pytest.raises(ValueError):
        FenicsBoxMesh(**kwargs)


@pytest.mark.parametrize("kwargs", [
    {"degree": 1.7},
    {"degree": 3},
    {"rtol": 0},
    {"atol": float("nan")},
    {"method": "none"},
    {"max_iterations": -1},
])
def test_bad_linear_solver(kwargs):
    with pytest.raises(ValueError):
        FenicsLinearOptions(**kwargs)


@pytest.mark.parametrize("kwargs", [
    {"boundary": "x-", "kind": "neumann", "transfer": 1},
    {"boundary": "x-", "kind": "robin", "transfer": 0},
    {"boundary": "x-", "kind": "unknown"},
])
def test_boundary_validation(kwargs):
    with pytest.raises(ValueError):
        FenicsScalarBoundary(**kwargs)


def test_no_duplicate_bc_and_invalid_time():
    bc = FenicsScalarBoundary("x-", "dirichlet", 1)
    with pytest.raises(ValueError, match="one boundary"):
        FenicsScalarProblem(FenicsBoxMesh(), (bc, bc))
    with pytest.raises(ValueError):
        FenicsTimeGrid(0.1, 2.5)
    with pytest.raises(ValueError):
        FenicsTimeGrid(0, 2)
    with pytest.raises(ValueError):
        PolynomialTerm(1, (-1, 0))


def test_native_import_failure_never_falls_back(monkeypatch):
    from pinneapple_simulation.external_solvers.fenics import native as module

    def unavailable():
        raise ImportError("native unavailable")

    monkeypatch.setattr(module, "_load_native", unavailable)
    config = FenicsScalarProblem(FenicsBoxMesh(), (FenicsScalarBoundary("x-", "dirichlet", 1),))
    with pytest.raises(ImportError, match="native unavailable"):
        solve_native(config)


@native
@pytest.mark.parametrize("cell,method", [("simplex", "direct"), ("tensor", "cg")])
def test_anisotropic_poisson_nonzero_source_and_mixed_bc(cell, method):
    # u=x(1-x)+y, K=[[2,1/4],[1/4,3]], -div(K grad(u))=4.
    # n·K grad(u)= +/- (3.25-.5*x) on y+/-; both x walls u=y.
    y = poly((1., (0, 1)))
    minus = poly((-3.25, (0, 0)), (0.5, (1, 0)))
    plus = poly((3.25, (0, 0)), (-0.5, (1, 0)))
    config = FenicsScalarProblem(
        FenicsBoxMesh(subdivisions=(6, 5), cell=cell),
        (FenicsScalarBoundary("x-", "dirichlet", y), FenicsScalarBoundary("x+", "dirichlet", y),
         FenicsScalarBoundary("y-", "neumann", minus), FenicsScalarBoundary("y+", "neumann", plus)),
        conductivity=((2., .25), (.25, 3.)), source=4.0,
        options=FenicsLinearOptions(degree=2, method=method),
    )
    result = solve_native(config)
    x, y = result.coordinates.T
    np.testing.assert_allclose(result.values[0, :, 0], x*(1-x)+y, atol=1e-8)
    assert result.diagnostics[0]["ksp_reason"] > 0
    assert result.provenance["parameters"]["conductivity"] == ((2., .25), (.25, 3.))
    assert result.connectivity.shape[1] == (6 if cell == "simplex" else 9)
    assert len(result.provenance["native_mesh_sha256"]) == 64
    sample = result.to_physical_sample()
    assert sample.is_mesh() and sample.state["u"].shape == (1, len(x))
    assert sample.geometry["dof_connectivity"].shape == result.connectivity.shape
    assert sample.to_train_dict(x_vars=["u"], y_vars=["u"], time_dim="time")["y"].shape == (1, len(x), 1)


@native
def test_affine_conductivity_robin_and_p1_exact_solution():
    # k=1+x, u=1+x => -div(k grad(u))=-1.
    # right wall n·k grad(u)+h u=2+2*2=6 => ambient=3.
    case = FenicsScalarProblem(
        FenicsBoxMesh(subdivisions=(7, 4)),
        (FenicsScalarBoundary("x-", "dirichlet", 1),
         FenicsScalarBoundary("x+", "robin", 3, transfer=2)),
        conductivity=AffineConductivity(1., (1., 0.)), source=-1,
        options=FenicsLinearOptions(method="gmres"), field_name="T", field_units="K",
    )
    result = solve_native(case)
    np.testing.assert_allclose(result.values[0, :, 0], 1+result.coordinates[:, 0], atol=1e-8)
    assert result.provenance["implicit_homogeneous_natural_boundaries"] == ["y+", "y-"]
    assert result.to_physical_sample().state["T"].attrs["units"] == "K"


@native
@pytest.mark.parametrize("cell", ["simplex", "tensor"])
def test_three_dimensional_scalar_box(cell):
    # Uniform slab with non-unit physical dimensions, u=(z-1)/2, K=4.
    case = FenicsScalarProblem(
        FenicsBoxMesh(((0, 0.2), (-0.1, 0.3), (1., 3.)), (2, 2, 4), cell),
        (FenicsScalarBoundary("z-", "dirichlet", 0), FenicsScalarBoundary("z+", "dirichlet", 1)),
        conductivity=4.0,
    )
    result = solve_native(case)
    np.testing.assert_allclose(result.values[0, :, 0], (result.coordinates[:, 2]-1)/2, atol=1e-9)
    assert result.connectivity.shape[1] == (4 if cell == "simplex" else 8)


@native
@pytest.mark.parametrize("dt,steps", [(0.1, 5), (0.05, 10)])
def test_transient_time_dependent_forcing_and_bc(dt, steps):
    # c*ut=2*(1+x), k=1, stationary gradient, exact BE with u=t*(1+x).
    source = poly((2., (0, 0)), (2., (1, 0)))
    left = poly((1., (0, 0), 1))
    right = poly((2., (0, 0), 1))
    case = FenicsScalarProblem(
        FenicsBoxMesh(subdivisions=(4, 3)),
        (FenicsScalarBoundary("x-", "dirichlet", left), FenicsScalarBoundary("x+", "dirichlet", right)),
        source=source, capacity=2, time=FenicsTimeGrid(dt, steps),
        field_name="temperature", field_units="K",
    )
    result = solve_native(case)
    np.testing.assert_allclose(result.times, np.arange(steps+1)*dt)
    np.testing.assert_allclose(result.values[:, :, 0], result.times[:, None]*(1+result.coordinates[:, 0]), atol=1e-9)
    assert len(result.diagnostics) == steps
    assert result.to_physical_sample().state["temperature"].shape == (steps+1, len(result.coordinates))


@native
@pytest.mark.parametrize("mode,dim", [("plane_stress", 2), ("plane_strain", 2), ("solid_3d", 3)])
def test_elasticity_vector_traction_and_body_force(mode, dim):
    # E=1000, nu=0, L=1: -E*ux''=10 and E*ux'(1)=20.
    case = FenicsElasticityProblem(
        FenicsBoxMesh(((0, 1),)*dim, (3,)*dim),
        (FenicsElasticBoundary("x-", "displacement", (0.,)*dim),
         FenicsElasticBoundary("x+", "traction", (20.,)+(0.,)*(dim-1))),
        1000., 0., mode=mode, body_force=(10.,)+(0.,)*(dim-1),
        options=FenicsLinearOptions(degree=2),
    )
    result = solve_native(case)
    x = result.coordinates[:, 0]
    np.testing.assert_allclose(result.values[0, :, 0], (30*x-5*x*x)/1000, atol=1e-9)
    np.testing.assert_allclose(result.values[0, :, 1:], 0, atol=1e-9)
    assert result.components == ("ux", "uy", "uz")[:dim]
    assert result.units == "m"


@native
def test_native_tagged_mesh_named_facets():
    from dolfinx import mesh
    from mpi4py import MPI

    msh = mesh.create_unit_square(MPI.COMM_SELF, 5, 4)
    # A real caller-imported mesh may have curved or non-axis-aligned domains;
    # this benchmark uses explicit native tags on a skewed parallelogram.
    msh.geometry.x[:, 0] += 0.5*msh.geometry.x[:, 1]
    msh.topology.create_connectivity(1, 2)
    groups = {"cold": 11, "hot": 21, "sides": 31}
    left = mesh.locate_entities_boundary(msh, 1, lambda x: np.isclose(x[0]-.5*x[1], 0))
    right = mesh.locate_entities_boundary(msh, 1, lambda x: np.isclose(x[0]-.5*x[1], 1))
    all_facets = mesh.exterior_facet_indices(msh.topology)
    rest = np.setdiff1d(all_facets, np.concatenate([left, right]))
    facets = np.concatenate([left, right, rest])
    values = np.repeat([11, 21, 31], [len(left), len(right), len(rest)]).astype(np.int32)
    order = np.argsort(facets)
    tags = mesh.meshtags(msh, 1, facets[order], values[order])
    # u=x-.5*y over skewed geometry, exact Dirichlet side group.
    affine = poly((1., (1, 0)), (-.5, (0, 1)))
    problem = FenicsScalarProblem(FenicsTaggedMesh(msh, tags, groups), (
        FenicsScalarBoundary("cold", "dirichlet", 0), FenicsScalarBoundary("hot", "dirichlet", 1),
        FenicsScalarBoundary("sides", "dirichlet", affine),
    ))
    result = solve_native(problem)
    np.testing.assert_allclose(result.values[0, :, 0], result.coordinates[:, 0]-.5*result.coordinates[:, 1], atol=1e-9)
    assert result.provenance["parameters"]["mesh"]["type"] == "native_tagged"
    incomplete = mesh.meshtags(msh, 1, facets[order][1:], values[order][1:])
    with pytest.raises(ValueError, match="partition"):
        solve_native(replace(problem, mesh=FenicsTaggedMesh(msh, incomplete, groups)))


@native
def test_invalid_physics_and_boundary_inputs_refused():
    mesh = FenicsBoxMesh(subdivisions=(2, 2))
    base = FenicsScalarProblem(mesh, (FenicsScalarBoundary("x-", "dirichlet", 0),))
    for variant, match in [
        (replace(base, boundaries=()), "anchoring"),
        (replace(base, boundaries=(FenicsScalarBoundary("unknown", "dirichlet"),)), "unknown boundary"),
        (replace(base, conductivity=((1., 2.), (2., 1.))), "positive definite"),
        (replace(base, conductivity=AffineConductivity(1., (-2., 0.))), "minimum conductivity"),
        (replace(base, source=poly((1., (0, 0), 1))), "time-dependent"),
        (replace(base, time=FenicsTimeGrid(.1, 2, initial=1)), "initial data"),
        (replace(base, boundaries=base.boundaries+(FenicsScalarBoundary("y-", "dirichlet", 1),)),
         "inconsistent Dirichlet"),
    ]:
        with pytest.raises(ValueError, match=match):
            solve_native(variant)
    with pytest.raises(ValueError, match="rigid body"):
        solve_native(FenicsElasticityProblem(mesh, (), 1000, .2))


@native
def test_positive_reaction_anchors_pure_natural_bc():
    result = solve_native(FenicsScalarProblem(FenicsBoxMesh(subdivisions=(4, 3)), source=6, reaction=2))
    np.testing.assert_allclose(result.values[0, :, 0], 3, atol=1e-10)


@native
@pytest.mark.parametrize("mode,dim", [("plane_stress", 2), ("plane_strain", 2), ("solid_3d", 3)])
def test_elasticity_poisson_contraction_and_constitutive_law(mode, dim):
    E, nu, traction = 1000., 0.3, 20.
    if mode == "plane_strain":
        axial = traction * (1-nu**2) / E
        transverse = -traction * nu * (1+nu) / E
    else:
        axial = traction / E
        transverse = -traction * nu / E
    constrained = [0.] + [
        poly((transverse, tuple(1 if i == ax else 0 for i in range(dim))))
        for ax in range(1, dim)
    ]
    case = FenicsElasticityProblem(
        FenicsBoxMesh(((0, 1),)*dim, (3,)*dim),
        (FenicsElasticBoundary("x-", "displacement", tuple(constrained)),
         FenicsElasticBoundary("x+", "traction", (traction,)+(0.,)*(dim-1))),
        E, nu, mode=mode,
    )
    result = solve_native(case)
    expected = result.coordinates * np.array([axial] + [transverse]*(dim-1))
    np.testing.assert_allclose(result.values[0], expected, atol=1e-9)


@native
def test_transient_insulated_domain_and_robin_anchor():
    # Uniform insulated body with capacity c=2 and source=4: T=2+2t.
    case = FenicsScalarProblem(FenicsBoxMesh(subdivisions=(3, 4)), capacity=2, source=4,
                              time=FenicsTimeGrid(.2, 4, initial=2))
    result = solve_native(case)
    np.testing.assert_allclose(result.values[:, :, 0],
                               np.broadcast_to((2+2*result.times)[:, None], result.values.shape[:2]), atol=1e-9)
    robin = replace(case, boundaries=(FenicsScalarBoundary("x+", "robin", 4., transfer=2),),
                    source=0., time=None)
    result = solve_native(robin)
    np.testing.assert_allclose(result.values[0, :, 0], 4., atol=1e-9)


@native
def test_tagged_mesh_rejects_tags_from_another_identical_topology():
    from dolfinx import mesh
    from mpi4py import MPI

    a = mesh.create_unit_square(MPI.COMM_SELF, 2, 2)
    b = mesh.create_unit_square(MPI.COMM_SELF, 2, 2)
    for m in (a, b):
        m.topology.create_connectivity(1, 2)
    faces = mesh.exterior_facet_indices(a.topology)
    tags = mesh.meshtags(a, 1, faces, np.full(len(faces), 1, dtype=np.int32))
    config = FenicsScalarProblem(FenicsTaggedMesh(b, tags, {"wall": 1}),
                                 (FenicsScalarBoundary("wall", "dirichlet", 0),))
    with pytest.raises(ValueError, match="belong"):
        solve_native(config)


@native
def test_true_nonconvergence_does_not_generate_fields():
    case = FenicsScalarProblem(
        FenicsBoxMesh(subdivisions=(15, 11)),
        (FenicsScalarBoundary("x-", "dirichlet", 0), FenicsScalarBoundary("x+", "dirichlet", 1)),
        source=poly((1., (1, 1))), options=FenicsLinearOptions(method="cg", max_iterations=1),
    )
    with pytest.raises(RuntimeError):  # petsc4py.PETSc.Error inherits RuntimeError
        solve_native(case)


@native
@pytest.mark.parametrize("cell", ["simplex", "tensor"])
def test_optional_native_cell_flux_uses_separate_sampling_axis(cell):
    config = FenicsScalarProblem(
        FenicsBoxMesh(subdivisions=(5, 4), cell=cell),
        (FenicsScalarBoundary("x-", "dirichlet", 0), FenicsScalarBoundary("x+", "dirichlet", 1)),
        conductivity=2., options=FenicsLinearOptions(include_cell_fields=True),
        field_units="K", flux_units="W/m^2",
    )
    r = solve_native(config)
    assert r.cell_values.shape == (1, len(r.connectivity), 2)
    np.testing.assert_allclose(r.cell_values[0, :, 0], -2., atol=1e-9)
    np.testing.assert_allclose(r.cell_values[0, :, 1], 0., atol=1e-9)
    sample = r.to_physical_sample()
    assert sample.state["flux_x"].dims == ("time", "cell")
    assert sample.state["flux_x"].attrs["units"] == "W/m^2"
    assert sample.state["u"].dims == ("time", "node")
    assert sample.state["cell_x"].shape == (len(r.connectivity),)


@native
def test_optional_native_stress_tensor():
    config = FenicsElasticityProblem(
        FenicsBoxMesh(subdivisions=(3, 3)),
        (FenicsElasticBoundary("x-", "displacement", (0., 0.)),
         FenicsElasticBoundary("x+", "traction", (20., 0.))),
        1000., 0., mode="plane_stress", options=FenicsLinearOptions(include_cell_fields=True),
    )
    r = solve_native(config)
    assert r.cell_components == ("sigma_xx", "sigma_xy", "sigma_yx", "sigma_yy")
    np.testing.assert_allclose(r.cell_values[0, :, 0], 20., atol=1e-8)
    np.testing.assert_allclose(r.cell_values[0, :, 1:], 0., atol=1e-8)
    assert r.to_physical_sample().state["sigma_xx"].attrs["units"] == "Pa"


@native
def test_optional_transient_flux_at_all_time_frames():
    config = FenicsScalarProblem(
        FenicsBoxMesh(subdivisions=(2, 3)),
        (FenicsScalarBoundary("x-", "dirichlet", 0), FenicsScalarBoundary("x+", "dirichlet", 1)),
        conductivity=2., options=FenicsLinearOptions(include_cell_fields=True),
        time=FenicsTimeGrid(.1, 2, initial=poly((1., (1, 0)))), flux_units="W/m^2",
    )
    r = solve_native(config)
    np.testing.assert_allclose(r.cell_values[:, :, 0], -2., atol=1e-9)
    np.testing.assert_allclose(r.cell_values[:, :, 1], 0., atol=1e-9)


@native
def test_p1_poisson_mesh_refinement():
    # u=x(1-x)y(1-y). Its laplacian has an analytic polynomial source.
    source = poly((2., (1, 0)), (-2., (2, 0)),
                  (2., (0, 1)), (-2., (0, 2)))
    bcs = tuple(FenicsScalarBoundary(side, "dirichlet", 0) for side in ("x-", "x+", "y-", "y+"))
    errors = []
    for n in (8, 16, 32):
        result = solve_native(FenicsScalarProblem(FenicsBoxMesh(subdivisions=(n, n)), bcs, source=source))
        # Cell barycentre samples of piecewise-linear FEM, not merely nodal error.
        centroids = result.coordinates[result.connectivity].mean(axis=1)
        evaluated = result.values[0, result.connectivity, 0].mean(axis=1)
        x, y = centroids.T
        errors.append(float(np.sqrt(np.mean((evaluated - x*(1-x)*y*(1-y))**2))))
    assert errors[2] < errors[1]*.36 < errors[0]*.36**2
