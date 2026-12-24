"""Strict, typed native DOLFINx FEM workflow for thermal and elastic continua.

The compact rectangular ProblemSpec reference solver and the legacy FEniCSBridge
remain unchanged. This opt-in workflow assembles real variational forms using
DOLFINx, rather than inferring boundary conditions or falling back to another
solver. Numeric data and polynomial coefficients are declarative; no expression
strings or arbitrary scripts are evaluated.
"""
from __future__ import annotations

import hashlib
import inspect
import math
import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np


def _number(value, label: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    if isinstance(value, (bool, np.bool_, str, bytes)) or not np.isscalar(value) or np.iscomplexobj(value):
        raise ValueError(f"{label} must be a real finite scalar")
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a real finite scalar") from exc
    if not math.isfinite(value) or positive and value <= 0 or nonnegative and value < 0:
        raise ValueError(f"{label} has an invalid value")
    return value


def _integer(value, label: str, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return int(value)


@dataclass(frozen=True)
class PolynomialTerm:
    """Coefficient times a monomial in physical coordinates and, optionally, time."""

    coefficient: float
    powers: tuple[int, ...]
    time_power: int = 0

    def __post_init__(self):
        _number(self.coefficient, "polynomial coefficient")
        for power in self.powers:
            _integer(power, "spatial power")
        _integer(self.time_power, "time power")


@dataclass(frozen=True)
class ScalarPolynomial:
    """Sum of terms (constant data may instead be given as a number)."""

    terms: tuple[PolynomialTerm, ...]

    def __post_init__(self):
        if not self.terms or not all(isinstance(t, PolynomialTerm) for t in self.terms):
            raise ValueError("polynomial requires PolynomialTerm entries")


Scalar = float | ScalarPolynomial
Vector = tuple[Scalar, ...]


def _validate_scalar(value: Scalar, dim: int, label: str, *, time_allowed: bool = True):
    if isinstance(value, ScalarPolynomial):
        if any(len(t.powers) != dim for t in value.terms):
            raise ValueError(f"{label}: polynomial powers must have dimension {dim}")
        if not time_allowed and any(t.time_power for t in value.terms):
            raise ValueError(f"{label}: time-dependent data are not supported here")
    else:
        _number(value, label)


def _eval_scalar(value: Scalar, coordinates, time):
    """Same polynomial algebra for UFL symbolic and numpy nodal coordinates."""
    if not isinstance(value, ScalarPolynomial):
        return float(value)
    total = 0.0
    for term in value.terms:
        contribution = float(term.coefficient)
        if term.time_power:
            contribution = contribution * time ** term.time_power
        for axis, exponent in enumerate(term.powers):
            if exponent:
                contribution = contribution * coordinates[axis] ** exponent
        total = total + contribution
    return total


def _numpy_scalar(value, x, time):
    array = np.broadcast_to(_eval_scalar(value, x, time), (x.shape[1],)).astype(float, copy=True)
    if not np.isfinite(array).all():
        raise ValueError("prescribed data evaluate to non-finite values")
    return array


@dataclass(frozen=True)
class FenicsBoxMesh:
    """Axis-aligned rectangle (2-D) or brick (3-D), with named sides x-/x+/y-/... .

    Each axis has explicit physical bounds and cell subdivisions. Simplex cells
    (triangles/tetrahedra) and tensor-product cells (quadrilaterals/hexahedra) are
    exposed as native DOLFINx mesh choices.
    """

    bounds: tuple[tuple[float, float], ...] = ((0.0, 1.0), (0.0, 1.0))
    subdivisions: tuple[int, ...] = (16, 16)
    cell: Literal["simplex", "tensor"] = "simplex"

    def __post_init__(self):
        if len(self.bounds) not in (2, 3) or len(self.subdivisions) != len(self.bounds):
            raise ValueError("box mesh requires two or three axes with matching subdivisions")
        for axis, interval in enumerate(self.bounds):
            if len(interval) != 2:
                raise ValueError("each mesh axis requires two endpoints")
            lo, hi = (_number(v, "mesh endpoint") for v in interval)
            if hi <= lo:
                raise ValueError("mesh bounds must be increasing")
            _integer(self.subdivisions[axis], "mesh subdivisions", 1)
        if self.cell not in ("simplex", "tensor"):
            raise ValueError("mesh cell must be simplex or tensor")


@dataclass(frozen=True)
class FenicsTaggedMesh:
    """A caller-owned DOLFINx mesh and exterior-facet MeshTags.

    The caller can import a Gmsh/XDMF mesh with DOLFINx and pass the native
    objects directly. Every exterior facet must belong to one named group;
    interior tags, missing faces, duplicate group IDs and MPI meshes are
    rejected in this workflow. The mesh must be connected, full-dimensional
    and have first-degree geometry (P2 solution fields are supported). No Python source or case scripts are executed.
    """

    mesh: Any
    facet_tags: Any
    boundaries: Mapping[str, int]

    def __post_init__(self):
        if not self.boundaries or any(not isinstance(s, str) or not s for s in self.boundaries):
            raise ValueError("tagged mesh requires named exterior facet groups")
        for tag in self.boundaries.values():
            _integer(tag, "boundary tag", 1)
        if len(set(self.boundaries.values())) != len(self.boundaries):
            raise ValueError("boundary tag IDs must be unique")


Mesh = FenicsBoxMesh | FenicsTaggedMesh


@dataclass(frozen=True)
class FenicsLinearOptions:
    """Continuous Lagrange degree and PETSc linear solver settings.

    LU is the deterministic direct default (iterative tolerances do not
    apply to a direct factorisation). CG/Jacobi and GMRES/ILU are
    configurable iterative alternatives; unsupported combinations are not
    silently substituted. Only real, serial problems are handled.
    """

    degree: int = 1
    method: Literal["direct", "cg", "gmres"] = "direct"
    rtol: float = 1e-10
    atol: float = 1e-12
    max_iterations: int = 10000
    include_cell_fields: bool = False

    def __post_init__(self):
        if _integer(self.degree, "element degree", 1) not in (1, 2):
            raise ValueError("degree must be 1 or 2")
        if self.method not in ("direct", "cg", "gmres"):
            raise ValueError("linear method must be direct, cg or gmres")
        if _number(self.rtol, "relative tolerance", positive=True) >= 1:
            raise ValueError("relative tolerance must be less than one")
        _number(self.atol, "absolute tolerance", nonnegative=True)
        _integer(self.max_iterations, "max_iterations", 1)
        if not isinstance(self.include_cell_fields, bool):
            raise ValueError("include_cell_fields must be boolean")

    def petsc_options(self):
        solver, pc = {"direct": ("preonly", "lu"), "cg": ("cg", "jacobi"),
                      "gmres": ("gmres", "ilu")}[self.method]
        options = {"ksp_type": solver, "pc_type": pc, "ksp_error_if_not_converged": True}
        if self.method != "direct":
            options.update(ksp_rtol=self.rtol, ksp_atol=self.atol, ksp_max_it=self.max_iterations)
        return options


@dataclass(frozen=True)
class AffineConductivity:
    """Scalar conductivity k(x)=intercept + gradient·x, strictly positive on the mesh's bounding box."""

    intercept: float
    gradient: tuple[float, ...]

    def __post_init__(self):
        _number(self.intercept, "conductivity intercept")
        for value in self.gradient:
            _number(value, "conductivity gradient")


Conductivity = float | AffineConductivity | tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class FenicsScalarBoundary:
    """For -div(K grad(u)), flux is outward n·K grad(u), not -n·K grad(u).

    'dirichlet': u=value; 'neumann': n·K grad(u)=value;
    'robin': n·K grad(u)+transfer*u=transfer*value (ambient).
    An omitted named side is homogeneous natural Neumann.
    """

    boundary: str
    kind: Literal["dirichlet", "neumann", "robin"]
    value: Scalar = 0.0
    transfer: float | None = None

    def __post_init__(self):
        if not isinstance(self.boundary, str) or not self.boundary:
            raise ValueError("boundary requires a name")
        if self.kind not in ("dirichlet", "neumann", "robin"):
            raise ValueError("unsupported scalar boundary kind")
        if self.kind == "robin":
            _number(self.transfer, "Robin transfer coefficient", positive=True)
        elif self.transfer is not None:
            raise ValueError("transfer is only valid for Robin boundaries")


@dataclass(frozen=True)
class FenicsTimeGrid:
    """Uniform backward-Euler steps starting at t=0, with a declarative initial value."""

    dt: float
    steps: int
    initial: Scalar = 0.0

    def __post_init__(self):
        _number(self.dt, "time step", positive=True)
        _integer(self.steps, "number of time steps", 1)
        _number(self.dt * self.steps, "final time", positive=True)


@dataclass(frozen=True)
class FenicsScalarProblem:
    """Solve c u_t - div(K grad(u)) + reaction*u = source on a 2/3-D mesh.

    Without time, c u_t is absent (steady heat, Poisson, diffusion-reaction).
    Conductivity is either a positive constant, a constant symmetric positive
    definite tensor, or the spatially affine scalar k(x). The caller supplies
    consistent units; field_units metadata is descriptive, not unit conversion.
    """

    mesh: Mesh
    boundaries: tuple[FenicsScalarBoundary, ...] = ()
    conductivity: Conductivity = 1.0
    reaction: float = 0.0
    source: Scalar = 0.0
    capacity: float = 1.0
    time: FenicsTimeGrid | None = None
    options: FenicsLinearOptions = field(default_factory=FenicsLinearOptions)
    field_name: str = "u"
    field_units: str = "1"
    flux_units: str | None = None

    def __post_init__(self):
        _number(self.reaction, "reaction coefficient", nonnegative=True)
        _number(self.capacity, "capacity", positive=True)
        if (not isinstance(self.field_name, str) or not self.field_name.strip()
                or self.field_name in {"x", "y", "z", "time", "node", "cell", "cell_x", "cell_y", "cell_z"}
                or not isinstance(self.field_units, str) or not self.field_units.strip()):
            raise ValueError("field needs a nonempty, non-coordinate name and explicit units")
        _validate_common(self)
        if self.flux_units is not None and (not isinstance(self.flux_units, str) or not self.flux_units.strip()):
            raise ValueError("flux_units must be a nonempty string when supplied")
        if self.options.include_cell_fields and self.flux_units is None:
            raise ValueError("explicit flux_units are required when requesting derived scalar flux")
        if self.time is not None and not isinstance(self.time, FenicsTimeGrid):
            raise ValueError("time must be FenicsTimeGrid")
        if not all(isinstance(b, FenicsScalarBoundary) for b in self.boundaries):
            raise ValueError("scalar boundaries must be FenicsScalarBoundary objects")



@dataclass(frozen=True)
class FenicsElasticBoundary:
    """Prescribed full vector 'displacement' or stress traction vector on a named side."""

    boundary: str
    kind: Literal["displacement", "traction"]
    value: Vector

    def __post_init__(self):
        if not isinstance(self.boundary, str) or not self.boundary:
            raise ValueError("boundary requires a name")
        if self.kind not in ("displacement", "traction"):
            raise ValueError("unsupported elasticity boundary kind")


@dataclass(frozen=True)
class FenicsElasticityProblem:
    """Small-strain, isotropic linear static elasticity with body forces and face tractions.

    2-D plane stress and plane strain are distinct constitutive laws. 3-D uses
    the 3-D Lamé coefficients. Displacements and tractions use full vectors;
    unspecified faces have zero traction. Coordinates/material/load data must
    be supplied in consistent SI units (m, Pa, N/m³ for body forces).
    """

    mesh: Mesh
    boundaries: tuple[FenicsElasticBoundary, ...]
    young_modulus: float
    poisson_ratio: float
    mode: Literal["plane_stress", "plane_strain", "solid_3d"] = "plane_strain"
    body_force: Vector | None = None
    options: FenicsLinearOptions = field(default_factory=FenicsLinearOptions)

    def __post_init__(self):
        _number(self.young_modulus, "Young's modulus", positive=True)
        nu = _number(self.poisson_ratio, "Poisson ratio")
        if not -1 < nu < 0.5:
            raise ValueError("Poisson ratio must be in (-1, 0.5)")
        if self.mode not in ("plane_stress", "plane_strain", "solid_3d"):
            raise ValueError("unsupported elasticity mode")
        if not all(isinstance(b, FenicsElasticBoundary) for b in self.boundaries):
            raise ValueError("elasticity boundaries must be FenicsElasticBoundary objects")
        _validate_common(self)


def _validate_common(problem):
    if not isinstance(problem.mesh, (FenicsBoxMesh, FenicsTaggedMesh)):
        raise ValueError("mesh must be FenicsBoxMesh or FenicsTaggedMesh")
    if not isinstance(problem.options, FenicsLinearOptions):
        raise ValueError("options must be FenicsLinearOptions")
    if len({b.boundary for b in problem.boundaries}) != len(problem.boundaries):
        raise ValueError("one boundary condition per named facet group")


@dataclass(frozen=True)
class FenicsNativeResult:
    """Finite DOF coordinates, topology and fields; values shape (time, node, component).

    Connectivity indexes Lagrange DOF nodes in native cell ordering.
    Optional cell_values use distinct native DG0 interpolation coordinates;
    they are not cell averages, and never aligned as nodal data. For P2
    this is higher-order topology, not a linear VTK cell. It is not a
    coordinate-grid guess, and no extrapolation or interpolation is applied.
    """

    coordinates: np.ndarray
    connectivity: np.ndarray
    times: np.ndarray
    values: np.ndarray
    components: tuple[str, ...]
    units: str
    provenance: dict[str, Any]
    diagnostics: tuple[dict[str, Any], ...]
    cell_coordinates: np.ndarray | None = None
    cell_values: np.ndarray | None = None
    cell_components: tuple[str, ...] = ()
    cell_units: str | None = None

    def to_physical_sample(self):
        """Export to the existing UPD PhysicalSample schema with explicit time and node dimensions."""
        import xarray as xr

        from pinneapple_data.physical_sample import PhysicalSample

        dim = self.coordinates.shape[1]
        axes = ("x", "y", "z")[:dim]
        coords = {"time": self.times.copy(), "node": np.arange(len(self.coordinates)),
                  **{axis: ("node", self.coordinates[:, i].copy()) for i, axis in enumerate(axes)}}
        variables = {c: (("time", "node"), self.values[:, :, i].copy(), {"units": self.units})
                     for i, c in enumerate(self.components)}
        derived_units = {}
        if self.cell_values is not None:
            coords.update({"cell": np.arange(len(self.cell_coordinates)),
                           **{"cell_" + axis: ("cell", self.cell_coordinates[:, i].copy())
                              for i, axis in enumerate(axes)}})
            variables.update({c: (("time", "cell"), self.cell_values[:, :, i].copy(),
                                  {"units": self.cell_units, "location": "DG0 interpolation point"})
                              for i, c in enumerate(self.cell_components)})
            derived_units = {**dict.fromkeys(self.cell_components, self.cell_units),
                             **dict.fromkeys(("cell_" + axis for axis in axes), "m")}
        state = xr.Dataset(variables, coords=coords)
        return PhysicalSample(
            state=state,
            geometry={"dof_coordinates": self.coordinates.copy(), "dof_connectivity": self.connectivity.copy(),
                      "cell": self.provenance["cell"], "degree": self.provenance["degree"]},
            schema={"equation": self.provenance["equation"],
                    "units": {**dict.fromkeys(axes, "m"), **dict.fromkeys(self.components, self.units),
                              "time": "s", **derived_units}},
            domain={"type": "mesh", "coords": axes, "time": "time", "node": "node"},
            provenance=dict(self.provenance), extras={"solver_diagnostics": list(self.diagnostics)},
        )


def _check_connected(msh):
    """Reject disconnected components rather than accidentally solve an unanchored nullspace."""
    dim = msh.topology.dim
    msh.topology.create_connectivity(dim, dim - 1)
    msh.topology.create_connectivity(dim - 1, dim)
    cells_to_facets = msh.topology.connectivity(dim, dim - 1)
    facets_to_cells = msh.topology.connectivity(dim - 1, dim)
    count = msh.topology.index_map(dim).size_local
    if count == 0:
        raise ValueError("mesh has no cells")
    visited = {0}
    pending = [0]
    while pending:
        cell = pending.pop()
        for face in cells_to_facets.links(cell):
            for neighbour in facets_to_cells.links(face):
                neighbour = int(neighbour)
                if neighbour not in visited:
                    visited.add(neighbour)
                    pending.append(neighbour)
    if len(visited) != count:
        raise NotImplementedError("disconnected domains are not supported in the native workflow")


def _mesh_and_tags(spec, femmesh, comm):
    if isinstance(spec, FenicsTaggedMesh):
        msh, tags = spec.mesh, spec.facet_tags
        if not isinstance(msh, femmesh.Mesh) or not isinstance(tags, femmesh.MeshTags):
            raise ValueError("tagged mesh requires native DOLFINx Mesh and MeshTags")
        if msh.comm.size != 1:
            raise NotImplementedError("native result extraction is serial only")
        if msh.topology.dim not in (2, 3) or msh.geometry.dim != msh.topology.dim:
            raise NotImplementedError("only full-dimensional 2-D/3-D domains supported")
        msh.topology.create_connectivity(msh.topology.dim - 1, msh.topology.dim)
        exterior = np.asarray(femmesh.exterior_facet_indices(msh.topology))
        if (tags.dim != msh.topology.dim - 1 or not np.array_equal(np.sort(tags.indices), np.sort(exterior))
                or set(tags.values) != set(spec.boundaries.values())):
            raise ValueError("facet tags must partition this mesh's entire exterior into named groups")
        # MeshTags carry a mesh topology reference in DOLFINx. Verify it
        # whenever the backend exposes it; dimensions/indices are also checked.
        tag_topology = getattr(tags, "topology", None)
        mesh_topology = getattr(msh.topology, "_cpp_object", msh.topology)
        if tag_topology is not None and getattr(tag_topology, "_cpp_object", tag_topology) is not mesh_topology:
            raise ValueError("facet tags do not belong to the supplied mesh")
        return msh, tags, dict(spec.boundaries)

    dim = len(spec.bounds)
    lo, hi = (np.asarray(p, dtype=float) for p in zip(*spec.bounds, strict=True))
    n = list(spec.subdivisions)
    if dim == 2:
        ct = femmesh.CellType.triangle if spec.cell == "simplex" else femmesh.CellType.quadrilateral
        msh = femmesh.create_rectangle(comm, [lo, hi], n, cell_type=ct)
    else:
        ct = femmesh.CellType.tetrahedron if spec.cell == "simplex" else femmesh.CellType.hexahedron
        msh = femmesh.create_box(comm, [lo, hi], n, cell_type=ct)
    fdim = dim - 1
    msh.topology.create_connectivity(fdim, dim)
    groups = {}
    facets_all, ids_all = [], []
    for axis, name in enumerate(("x", "y", "z")[:dim]):
        for sign, edge in (("-", lo[axis]), ("+", hi[axis])):
            tag = len(groups) + 1
            groups[name + sign] = tag
            tol = (hi[axis] - lo[axis]) / n[axis] * 1e-7
            facets = femmesh.locate_entities_boundary(msh, fdim,
                       lambda x, ax=axis, b=edge, eps=tol: np.isclose(x[ax], b, atol=eps, rtol=0))
            if not len(facets):
                raise RuntimeError("DOLFINx failed to locate a box wall")
            facets_all.append(facets)
            ids_all.append(np.full(len(facets), tag, dtype=np.int32))
    facets, ids = np.concatenate(facets_all), np.concatenate(ids_all)
    order = np.argsort(facets)
    exterior = femmesh.exterior_facet_indices(msh.topology)
    if not np.array_equal(facets[order], np.sort(exterior)):
        raise RuntimeError("generated facets do not partition the mesh exterior")
    return msh, femmesh.meshtags(msh, fdim, facets[order], ids[order]), groups


def _conductivity(value, x, coordinates, dim, ufl):
    if isinstance(value, AffineConductivity):
        if len(value.gradient) != dim:
            raise ValueError("conductivity gradient dimension mismatch")
        gradient = np.asarray(value.gradient)
        lo, hi = coordinates.min(axis=0), coordinates.max(axis=0)
        minimum = value.intercept + np.dot(gradient, np.where(gradient >= 0, lo, hi))
        maximum = value.intercept + np.dot(gradient, np.where(gradient >= 0, hi, lo))
        _number(minimum, "minimum conductivity on mesh bounding box", positive=True)
        _number(maximum, "maximum conductivity on mesh bounding box", positive=True)
        return float(value.intercept) + sum(float(g) * x[i] for i, g in enumerate(gradient))
    if np.isscalar(value):
        return _number(value, "conductivity", positive=True)
    if np.iscomplexobj(value):
        raise ValueError("conductivity tensor must be real")
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != (dim, dim) or not np.isfinite(matrix).all()
            or not np.allclose(matrix, matrix.T, rtol=1e-12, atol=0.0)
            or np.min(np.linalg.eigvalsh(matrix)) <= 0):
        raise ValueError("conductivity tensor must be finite, symmetric and positive definite")
    return ufl.as_matrix(matrix.tolist())


def _hash_arrays(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        digest.update(str((a.shape, a.dtype.str)).encode("ascii"))
        digest.update(a.tobytes())
    return digest.hexdigest()


def _load_native():
    try:
        from mpi4py import MPI  # noqa: I001 - initialise MPI before importing DOLFINx

        import dolfinx
        import ufl
        from basix.ufl import element
        from dolfinx import fem, mesh
        from dolfinx.fem.petsc import LinearProblem
        from petsc4py import PETSc
    except ImportError as exc:
        from .solver import FEniCSUnavailable

        raise FEniCSUnavailable("native workflow requires DOLFINx, Basix, UFL, MPI and PETSc") from exc
    if MPI.COMM_WORLD.size != 1:
        raise NotImplementedError("native workflow currently requires serial MPI")
    if np.dtype(PETSc.ScalarType).kind != "f":
        raise NotImplementedError("native workflow requires a real PETSc scalar build")
    return MPI, dolfinx, ufl, element, fem, mesh, LinearProblem, PETSc


def solve_native(problem: FenicsScalarProblem | FenicsElasticityProblem) -> FenicsNativeResult:
    """Solve an explicitly declared native problem; errors never become fields.

    DOLFINx 0.9 API is used, with the newer LinearProblem option prefix
    handled when present. Parallel execution, nonlinear/contact/dynamic
    mechanics, arbitrary UFL forms and mixed function spaces are deliberately
    outside this typed API (trusted user callables can use the existing
    generic_contract.FEniCSxAdapter for other native variational problems).
    """
    if not isinstance(problem, (FenicsScalarProblem, FenicsElasticityProblem)):
        raise TypeError("expected a FenicsScalarProblem or FenicsElasticityProblem")
    _validate_common(problem)
    MPI, dolfinx, ufl, element, fem, mesh, LinearProblem, PETSc = _load_native()
    msh, tags, groups = _mesh_and_tags(problem.mesh, mesh, MPI.COMM_SELF)
    _check_connected(msh)
    if msh.geometry.cmap.degree != 1:
        raise NotImplementedError("only first-degree mesh geometry is supported; P2 solution fields remain available")
    dim = msh.geometry.dim
    scalar = isinstance(problem, FenicsScalarProblem)
    time_grid = problem.time if scalar else None
    names = [b.boundary for b in problem.boundaries]
    if set(names) - groups.keys():
        raise ValueError(f"unknown boundary groups: {sorted(set(names) - groups.keys())}")
    if not scalar and ((dim == 3) != (problem.mode == "solid_3d")):
        raise ValueError("elasticity mode does not match domain dimension")
    bs = 1 if scalar else dim
    shape = () if scalar else (dim,)
    V = fem.functionspace(msh, element("Lagrange", msh.topology.cell_name(), problem.options.degree, shape=shape))
    if V.dofmap.index_map_bs != bs:
        raise RuntimeError("unexpected native DOF block size")
    coordinates = np.asarray(V.tabulate_dof_coordinates()[:, :dim], dtype=float).copy()
    ncells = msh.topology.index_map(msh.topology.dim).size_local
    cells = np.vstack([V.dofmap.cell_dofs(i) for i in range(ncells)]).astype(np.int64)
    if (not len(coordinates) or not len(cells) or not np.isfinite(coordinates).all()
            or cells.min() < 0 or cells.max() >= len(coordinates)
            or len(coordinates) != V.dofmap.index_map.size_local):
        raise RuntimeError("native DOF coordinates/connectivity are not a finite serial mesh")
    x = ufl.SpatialCoordinate(msh)
    t = fem.Constant(msh, PETSc.ScalarType(0.0))
    dx = ufl.Measure("dx", domain=msh)
    ds = ufl.Measure("ds", domain=msh, subdomain_data=tags)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)

    def coefficient(value):
        # Literal zero is simplified away by UFL (including its test function),
        # leaving a rank-zero linear form; a Constant preserves the test space.
        expression = _eval_scalar(value, x, t)
        return fem.Constant(msh, PETSc.ScalarType(expression)) if np.isscalar(expression) else expression

    previous = None
    if scalar:
        _validate_scalar(problem.source, dim, "source", time_allowed=time_grid is not None)
        K = _conductivity(problem.conductivity, x, coordinates, dim, ufl)
        grad = ufl.grad(u)
        flux = ufl.dot(K, grad) if getattr(K, "ufl_shape", ()) == (dim, dim) else K * grad
        a = (ufl.inner(flux, ufl.grad(v)) + float(problem.reaction) * u * v) * dx
        L = coefficient(problem.source) * v * dx
        if time_grid is not None:
            _validate_scalar(time_grid.initial, dim, "initial value", time_allowed=False)
            previous = fem.Function(V)
            previous.interpolate(lambda X: _numpy_scalar(time_grid.initial, X[:dim], 0.0))
            mass = float(problem.capacity / time_grid.dt)
            a += mass * u * v * dx
            L += mass * previous * v * dx
        if (time_grid is None and problem.reaction == 0
                and not any(b.kind in ("dirichlet", "robin") for b in problem.boundaries)):
            raise ValueError("steady diffusion requires Dirichlet, positive Robin or positive reaction anchoring")
        equation = "transient_diffusion_reaction" if time_grid else "steady_diffusion_reaction"
        components, units = (problem.field_name,), problem.field_units
    else:
        mu = problem.young_modulus / (2 * (1 + problem.poisson_ratio))
        nu = problem.poisson_ratio
        lam = problem.young_modulus * nu / (1 - nu**2) if problem.mode == "plane_stress" else (
              problem.young_modulus * nu / ((1 + nu) * (1 - 2*nu)))
        eps = ufl.sym(ufl.grad(u))
        stress = 2 * mu * eps + lam * ufl.tr(eps) * ufl.Identity(dim)
        a = ufl.inner(stress, ufl.sym(ufl.grad(v))) * dx
        body = (0.0,) * dim if problem.body_force is None else problem.body_force
        if len(body) != dim:
            raise ValueError("body force vector dimension mismatch")
        for value in body:
            _validate_scalar(value, dim, "body force", time_allowed=False)
        L = ufl.dot(ufl.as_vector([coefficient(f) for f in body]), v) * dx
        equation = "linear_elasticity_" + problem.mode
        components, units = ("ux", "uy", "uz")[:dim], "m"

    essential: list[tuple[np.ndarray, Any]] = []
    for bc in problem.boundaries:
        tag = groups[bc.boundary]
        if scalar:
            _validate_scalar(bc.value, dim, "boundary value", time_allowed=time_grid is not None)
            if bc.kind == "neumann":
                L += coefficient(bc.value) * v * ds(tag)
                continue
            if bc.kind == "robin":
                a += float(bc.transfer) * u * v * ds(tag)
                L += float(bc.transfer) * coefficient(bc.value) * v * ds(tag)
                continue
        else:
            if len(bc.value) != dim:
                raise ValueError("elastic boundary vector dimension mismatch")
            for value in bc.value:
                _validate_scalar(value, dim, "elasticity boundary value", time_allowed=False)
            if bc.kind == "traction":
                L += ufl.dot(ufl.as_vector([coefficient(f) for f in bc.value]), v) * ds(tag)
                continue
        dofs = np.asarray(fem.locate_dofs_topological(V, dim-1, tags.find(tag)), dtype=np.int32)
        if not len(dofs):
            raise ValueError(f"no native DOFs on boundary {bc.boundary}")
        essential.append((dofs, bc.value))

    # Apply full vector constraints only when enough points are fixed to remove
    # all rigid translations/rotations. Disconnected domains are rejected;
    # there is no fallback or implicit stabilisation.
    if not scalar:
        anchored = np.unique(np.concatenate([d for d, _ in essential])) if essential else np.array([], dtype=int)
        if len(anchored) < dim or np.linalg.matrix_rank(
            coordinates[anchored] - coordinates[anchored[0]]) < dim - 1:
            raise ValueError("elasticity requires full vector constraints removing rigid body modes")

    # A single constrained function avoids order-dependent conflicting
    # Dirichlet values on meeting walls. Essential values are evaluated on the
    # exact DOF coordinates, not an interpolated or guessed grid.
    g = fem.Function(V)
    constrained = np.unique(np.concatenate([d for d, _ in essential])) if essential else np.array([], dtype=np.int32)

    def update_boundary(now):
        expected = np.full((len(coordinates), bs), np.nan)
        for dofs, prescribed in essential:
            xyz = coordinates[dofs].T
            data = (_numpy_scalar(prescribed, xyz, now)[:, None] if scalar else
                    np.column_stack([_numpy_scalar(f, xyz, now) for f in prescribed]))
            old = expected[dofs]
            seen = np.isfinite(old).all(axis=1)
            if np.any(seen) and not np.allclose(old[seen], data[seen], rtol=1e-10, atol=1e-12):
                raise ValueError("inconsistent Dirichlet data where facet groups meet")
            expected[dofs] = data
        g.x.array[:] = np.nan_to_num(expected, nan=0.0).ravel()
        g.x.scatter_forward()
        return expected

    static_expected = update_boundary(0.0)
    bcs = [fem.dirichletbc(g, constrained)] if len(constrained) else []
    kwargs = {"petsc_options": problem.options.petsc_options()}
    if "petsc_options_prefix" in inspect.signature(LinearProblem).parameters:
        kwargs["petsc_options_prefix"] = "pinneapple_native_" + uuid.uuid4().hex + "_"
    linear = LinearProblem(a, L, bcs=bcs, **kwargs)

    frames, diagnostics, times = [], [], []
    if time_grid:
        initial = np.asarray(previous.x.array, dtype=float).reshape(-1, bs).copy()
        if (not np.isfinite(initial).all() or len(initial) != len(coordinates)
                or not np.allclose(initial[constrained], static_expected[constrained], rtol=1e-9, atol=1e-10)):
            raise ValueError("initial data must be finite and compatible with Dirichlet data at t=0")
        frames.append(initial)
        times.append(0.0)
    # Optional native cell-point diagnostics. DG0 interpolation points are
    # locations inside each cell (not exact cell-volume averages); this
    # preserves distinct node and cell axes in UPD and never invents samples.
    derived_coords, derived_names, derived_units = None, (), None
    derived_frames = []
    if problem.options.include_cell_fields:
        field_fn = fem.Function(V)
        axes = ("x", "y", "z")[:dim]
        if scalar:
            gradient = ufl.grad(field_fn)
            physical_flux = -ufl.dot(K, gradient) if getattr(K, "ufl_shape", ()) == (dim, dim) else -K*gradient
            derived_names = tuple("flux_" + ax for ax in axes)
            derived_expr = physical_flux
            derived_units = problem.flux_units
        else:
            e = ufl.sym(ufl.grad(field_fn))
            sigma = 2*mu*e + lam*ufl.tr(e)*ufl.Identity(dim)
            derived_names = tuple("sigma_" + i + j for i in axes for j in axes)
            derived_expr = ufl.as_vector([sigma[i, j] for i in range(dim) for j in range(dim)])
            derived_units = "Pa"
        if set(derived_names) & set(components):
            raise ValueError("primary field name clashes with a derived cell field")
        count = len(derived_names)
        W = fem.functionspace(msh, element("Lagrange", msh.topology.cell_name(), 0,
                                          discontinuous=True, shape=(count,)))
        if W.dofmap.index_map_bs != count:
            raise RuntimeError("unexpected native DG0 block size")
        cell_indices = np.array([W.dofmap.cell_dofs(i)[0] for i in range(ncells)], dtype=int)
        if len(np.unique(cell_indices)) != ncells or W.dofmap.index_map.size_local != ncells:
            raise RuntimeError("native DG0 cell DOFs do not form a bijection")
        derived_coords = W.tabulate_dof_coordinates()[cell_indices, :dim].copy()
        if not np.isfinite(derived_coords).all():
            raise RuntimeError("invalid native DG0 coordinates")
        points = W.element.interpolation_points
        expression = fem.Expression(derived_expr, points() if callable(points) else points)
        dg = fem.Function(W)

        def extract_cell_frame(frame):
            field_fn.x.array[:] = frame.ravel()
            field_fn.x.scatter_forward()
            dg.interpolate(expression)
            values = dg.x.array.reshape(-1, count)[cell_indices].copy()
            if values.shape != (ncells, count) or not np.isfinite(values).all():
                raise RuntimeError("invalid native cell field")
            return values

        if time_grid:
            derived_frames.append(extract_cell_frame(initial))

    schedule = [0.0] if time_grid is None else [i*float(time_grid.dt) for i in range(1, time_grid.steps+1)]
    for now in schedule:
        t.value = PETSc.ScalarType(now)
        expected = update_boundary(now)
        solution = linear.solve()
        reason = int(linear.solver.getConvergedReason())
        if reason <= 0:
            raise RuntimeError(f"DOLFINx linear solve did not converge: PETSc reason {reason}")
        solution.x.scatter_forward()
        frame = np.asarray(solution.x.array, dtype=float).reshape(-1, bs).copy()
        if frame.shape != (len(coordinates), bs) or not np.isfinite(frame).all():
            raise RuntimeError("DOLFINx returned invalid or non-finite DOF data")
        if not np.allclose(frame[constrained], expected[constrained], rtol=1e-9, atol=1e-10):
            raise RuntimeError("DOLFINx solution violates prescribed essential values")
        residual = float(linear.solver.getResidualNorm())
        if not math.isfinite(residual):
            raise RuntimeError("PETSc reported a non-finite residual norm")
        diagnostics.append({"time": now, "ksp_reason": reason, "iterations": int(linear.solver.getIterationNumber()),
                            "ksp_reported_residual": residual})
        frames.append(frame)
        if problem.options.include_cell_fields:
            derived_frames.append(extract_cell_frame(frame))
        times.append(now)
        if previous is not None:
            previous.x.array[:] = solution.x.array
            previous.x.scatter_forward()

    mesh_meta = (asdict(problem.mesh) if isinstance(problem.mesh, FenicsBoxMesh)
                 else {"type": "native_tagged", "boundaries": groups})
    parameters = ({k: asdict(value) if hasattr(value, "__dataclass_fields__") else value
                   for k, value in vars(problem).items() if k not in ("mesh", "boundaries")}
                  | {"mesh": mesh_meta, "boundaries": [asdict(b) for b in problem.boundaries]})
    provenance = {
        "source": "fenicsx", "backend": "dolfinx", "dolfinx_version": str(dolfinx.__version__),
        "petsc_version": ".".join(map(str, PETSc.Sys.getVersion())), "equation": equation,
        "dimension": dim, "cell": msh.topology.cell_name(), "degree": problem.options.degree,
        "axis_order": ("x", "y", "z")[:dim], "value_axes": ("time", "node", "component"),
        "time_scheme": "backward_euler" if time_grid else "steady",
        "n_cells": ncells, "n_nodes": len(coordinates), "native_mesh_sha256": _hash_arrays(
            coordinates, cells, np.asarray(tags.indices), np.asarray(tags.values)),
        "implicit_homogeneous_natural_boundaries": sorted(groups.keys() - set(names)),
        "parameters": parameters,
        "derived_location": "DG0 interpolation point per cell, not volume averages" if derived_frames else None,
    }
    return FenicsNativeResult(coordinates, cells, np.asarray(times), np.stack(frames),
                             components, units, provenance, tuple(diagnostics), derived_coords,
                             np.stack(derived_frames) if derived_frames else None, derived_names, derived_units)


__all__ = [
    "PolynomialTerm", "ScalarPolynomial", "FenicsBoxMesh", "FenicsTaggedMesh",
    "FenicsLinearOptions", "AffineConductivity", "FenicsScalarBoundary",
    "FenicsTimeGrid", "FenicsScalarProblem", "FenicsElasticBoundary",
    "FenicsElasticityProblem", "FenicsNativeResult", "solve_native",
]
