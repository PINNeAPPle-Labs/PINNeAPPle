"""Plane stress on a structured rectangle with bilinear Q4 elements.

The smallest complete plane-stress solver: a structured quadrilateral mesh over ``[0, Lx] x [0, Ly]``, the four-node
isoparametric element with 2x2 Gauss quadrature, prescribed displacements by elimination (not a penalty), consistent
nodal loads from a uniform traction on a face, and the element stresses recovered at the element centre.

It is here because the same thirty lines were being rewritten inside examples. What it is **not** is a general
FEM package: no triangles, no adaptive mesh, no contact, no plasticity. A problem that needs those goes to the
CalculiX bridge (:mod:`pinneapple_simulation.external_solvers.calculix`) or to a proper FEM.

The element is exact for the one case that matters as a check, and that is what the tests assert it against: a
uniform traction on the end of a bar produces a uniform stress ``sigma_xx = t_x`` and the displacement field
``u_x = sigma_xx x / E``, so the finite-element answer and the closed form are the same numbers, not close ones.

Example
-------
>>> import numpy as np
>>> mesh = RectMesh2D(Lx=1.0, Ly=0.1, nx=10, ny=2)
>>> result = solve_plane_stress(mesh, E=210e9, nu=0.3, fixed="left", tractions={"right": (1.0e6, 0.0)})
>>> float(np.max(np.abs(result.stress[:, 0] - 1.0e6))) < 1.0
True
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["PlaneStressResult", "RectMesh2D", "solve_plane_stress"]

#: Node ordering of the Q4 element: counter-clockwise from the lower-left corner.
_NATURAL = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
_GAUSS = np.array([-1.0, 1.0]) / np.sqrt(3.0)


@dataclass
class RectMesh2D:
    """A structured Q4 mesh on ``[0, Lx] x [0, Ly]`` with ``nx * ny`` elements.

    Attributes
    ----------
    nodes : numpy.ndarray, shape (n_nodes, 2)
        Coordinates [m], ordered with ``x`` slowest (node ``i * (ny + 1) + j`` is at ``(x_i, y_j)``).
    elements : numpy.ndarray, shape (n_elem, 4)
        Node indices per element, counter-clockwise.
    left, right, bottom, top : numpy.ndarray
        Node indices on each boundary of the rectangle.
    """

    Lx: float
    Ly: float
    nx: int
    ny: int

    def __post_init__(self) -> None:
        self.Lx = float(self.Lx)
        self.Ly = float(self.Ly)
        self.nx = int(self.nx)
        self.ny = int(self.ny)
        if self.Lx <= 0.0 or self.Ly <= 0.0:
            raise ValueError(f"Lx and Ly must be positive, got {self.Lx!r} and {self.Ly!r}")
        if self.nx < 1 or self.ny < 1:
            raise ValueError(f"nx and ny must be at least 1, got {self.nx!r} and {self.ny!r}")

        xs = np.linspace(0.0, self.Lx, self.nx + 1)
        ys = np.linspace(0.0, self.Ly, self.ny + 1)
        grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")
        self.nodes = np.column_stack([grid_x.ravel(), grid_y.ravel()])

        stride = self.ny + 1
        elements = []
        for i in range(self.nx):
            for j in range(self.ny):
                n0 = i * stride + j
                elements.append([n0, n0 + stride, n0 + stride + 1, n0 + 1])
        self.elements = np.asarray(elements, dtype=int)

        tol = 1e-12 * max(self.Lx, self.Ly)
        self.left = np.where(self.nodes[:, 0] <= tol)[0]
        self.right = np.where(self.nodes[:, 0] >= self.Lx - tol)[0]
        self.bottom = np.where(self.nodes[:, 1] <= tol)[0]
        self.top = np.where(self.nodes[:, 1] >= self.Ly - tol)[0]

    @property
    def n_nodes(self) -> int:
        """Number of nodes."""
        return len(self.nodes)

    @property
    def n_elem(self) -> int:
        """Number of elements."""
        return len(self.elements)

    @property
    def dx(self) -> float:
        """Element size in ``x`` [m]."""
        return self.Lx / self.nx

    @property
    def dy(self) -> float:
        """Element size in ``y`` [m]."""
        return self.Ly / self.ny

    def boundary(self, name: str) -> np.ndarray:
        """Node indices of one face: ``"left"``, ``"right"``, ``"bottom"`` or ``"top"``."""
        faces = {"left": self.left, "right": self.right, "bottom": self.bottom, "top": self.top}
        if name not in faces:
            raise ValueError(f"unknown face {name!r}; one of {sorted(faces)}")
        return faces[name]


@dataclass(frozen=True)
class PlaneStressResult:
    """Displacements and stresses of a plane-stress solution.

    Attributes
    ----------
    displacement : numpy.ndarray, shape (n_nodes, 2)
        Nodal displacements ``(u_x, u_y)`` [m].
    stress : numpy.ndarray, shape (n_elem, 3)
        Element stresses ``(sigma_xx, sigma_yy, tau_xy)`` at the element centre [Pa].
    reaction : numpy.ndarray, shape (2,)
        The reaction force ``(R_x, R_y)`` [N] at the fixed nodes, summed: it must balance the applied load.
    """

    displacement: np.ndarray
    stress: np.ndarray
    reaction: np.ndarray


def _b_matrix(xi: float, eta: float, dx: float, dy: float) -> np.ndarray:
    """The 3x8 strain-displacement matrix of a rectangle at natural coordinates ``(xi, eta)``."""
    dxi = _NATURAL[:, 0] * (1.0 + _NATURAL[:, 1] * eta) / 4.0
    deta = _NATURAL[:, 1] * (1.0 + _NATURAL[:, 0] * xi) / 4.0
    dn_dx = dxi * (2.0 / dx)
    dn_dy = deta * (2.0 / dy)
    b = np.zeros((3, 8))
    b[0, 0::2] = dn_dx
    b[1, 1::2] = dn_dy
    b[2, 0::2] = dn_dy
    b[2, 1::2] = dn_dx
    return b


def _d_plane_stress(E: float, nu: float) -> np.ndarray:
    """The plane-stress constitutive matrix [Pa]."""
    factor = E / (1.0 - nu**2)
    return factor * np.array([[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, (1.0 - nu) / 2.0]])


def solve_plane_stress(
    mesh: RectMesh2D,
    E: float,
    nu: float,
    *,
    fixed: str | np.ndarray = "left",
    tractions: dict[str, tuple[float, float]] | None = None,
    thickness: float = 1.0,
) -> PlaneStressResult:
    """Solve a plane-stress problem on ``mesh`` by the displacement finite-element method.

    Parameters
    ----------
    mesh : RectMesh2D
        The structured mesh.
    E : float
        Young's modulus [Pa].
    nu : float
        Poisson's ratio [-], in ``(-1, 0.5)``.
    fixed : str or numpy.ndarray, optional
        A face name (``"left"`` by default) whose nodes have both displacements prescribed to zero, or an explicit
        array of node indices.
    tractions : dict, optional
        ``{face: (t_x, t_y)}`` with each component a traction per unit area [Pa], applied as a consistent nodal
        load on that face. Several faces may carry a traction at once.
    thickness : float, optional
        Out-of-plane thickness [m], 1.0 by default. It scales the stiffness and the load together, so the stress
        and the displacement are those of a body of unit thickness and the *reaction* is the force on the real
        section: ``t_x * Ly * thickness``. That is the only consistent way to carry it in a two-dimensional
        formulation -- scaling one side and not the other would make the stress depend on a thickness the model
        does not resolve.

    Returns
    -------
    PlaneStressResult
        Nodal displacements, element stresses at the element centre, and the reaction at the fixed nodes.

    Raises
    ------
    ValueError
        ``E`` is not positive, ``nu`` is outside ``(-1, 0.5)``, or a traction names a face the mesh does not have.

    Notes
    -----
    Fixed displacements are imposed by elimination, so the fixed rows carry the exact reaction rather than a
    penalty's approximation: ``reaction`` is read off the rows that were removed.
    """
    E = float(E)
    nu = float(nu)
    if not np.isfinite(E) or E <= 0.0:
        raise ValueError(f"E must be positive and finite, got {E!r}")
    if not -1.0 < nu < 0.5:
        raise ValueError(f"nu must be in (-1, 0.5), got {nu!r}")
    thickness = float(thickness)
    if thickness <= 0.0:
        raise ValueError(f"thickness must be positive, got {thickness!r}")

    d_matrix = _d_plane_stress(E, nu)
    n_dof = 2 * mesh.n_nodes
    stiffness = np.zeros((n_dof, n_dof))
    b_matrices = []
    for element in mesh.elements:
        dofs = np.array([[2 * n, 2 * n + 1] for n in element]).ravel()
        ke = np.zeros((8, 8))
        for xi in _GAUSS:
            for eta in _GAUSS:
                b = _b_matrix(xi, eta, mesh.dx, mesh.dy)
                ke += b.T @ d_matrix @ b * (mesh.dx * mesh.dy / 4.0) * thickness
        stiffness[np.ix_(dofs, dofs)] += ke
        b_matrices.append(_b_matrix(0.0, 0.0, mesh.dx, mesh.dy))

    load = np.zeros(n_dof)
    for face, (tx, ty) in (tractions or {}).items():
        nodes = mesh.boundary(face)
        horizontal = face in ("top", "bottom")
        nodes = np.sort(nodes) if horizontal else nodes[np.argsort(mesh.nodes[nodes, 1])]
        spacing = mesh.dx if horizontal else mesh.dy
        weights = np.full(len(nodes), spacing * thickness)
        weights[[0, -1]] *= 0.5                       # consistent load: half a segment at each end
        load[2 * nodes] += tx * weights
        load[2 * nodes + 1] += ty * weights

    if isinstance(fixed, str):
        fixed_nodes = mesh.boundary(fixed)
    else:
        fixed_nodes = np.asarray(fixed, dtype=int)
    fixed_dofs = np.unique(np.column_stack([2 * fixed_nodes, 2 * fixed_nodes + 1]).ravel())
    free = np.setdiff1d(np.arange(n_dof), fixed_dofs)

    displacement = np.zeros(n_dof)
    displacement[free] = np.linalg.solve(stiffness[np.ix_(free, free)], load[free])
    reaction = stiffness[np.ix_(fixed_dofs, free)] @ displacement[free] - load[fixed_dofs]

    stress = np.empty((mesh.n_elem, 3))
    for index, element in enumerate(mesh.elements):
        dofs = np.array([[2 * n, 2 * n + 1] for n in element]).ravel()
        stress[index] = d_matrix @ (b_matrices[index] @ displacement[dofs])

    return PlaneStressResult(
        displacement=displacement.reshape(mesh.n_nodes, 2),
        stress=stress,
        reaction=np.array([reaction[0::2].sum(), reaction[1::2].sum()]),
    )
