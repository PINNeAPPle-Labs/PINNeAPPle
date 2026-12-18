"""Experimental, SI-normalised, static 3-D structural field cases.

Use the CAE Mesh and the ontology Material, not a second mesh/material format.
Initial scope: homogeneous isotropic linear elasticity, linear tetrahedra,
component-wise prescribed displacements and equivalent nodal forces.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pinneapple_core.mesh import Mesh as SimplexMesh
from pinneapple_core.ontology import Material

from .model import Mesh
from ..physical_units import convert

STRESS_COMPONENTS = ("xx", "yy", "zz", "xy", "yz", "xz")
EXTRA_CHANNELS = ("young_modulus_Pa", "poisson_ratio", "fix_x", "fix_y", "fix_z",
                  "bc_ux_m", "bc_uy_m", "bc_uz_m", "force_x_N", "force_y_N", "force_z_N")


def _array(value, shape, name):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    return value.copy()


@dataclass
class _StructuralResult:
    """Nodal SI displacement (m) and symmetric Cauchy stress (Pa), without shear factors."""

    displacement: np.ndarray
    stress: np.ndarray

    def __post_init__(self):
        n = len(self.displacement)
        self.displacement = _array(self.displacement, (n, 3), "displacement")
        self.stress = _array(self.stress, (n, 6), "stress")

    def channels(self):
        return np.concatenate((self.displacement, self.stress), axis=1)

    @classmethod
    def from_channels(cls, values):
        v = np.asarray(values)
        if v.ndim != 2 or v.shape[1] != 9:
            raise ValueError("expected (N, 9) displacement and stress channels")
        return cls(v[:, :3], v[:, 3:])


@dataclass
class _StructuralCase:
    """One load case; geometry is undeformed. All BC values/forces/results are in SI.

    The caller explicitly supplies coordinate_unit and the material's own units.
    Prescribed components are marked by fixed (N,3 bool); a zero prescribed
    displacement is not the same as an unconstrained component. Nodal forces
    are assembled equivalent forces, not pressure or traction samples.
    geometry_id groups all remeshes/load cases of the same geometry for splits.
    """

    id: str
    geometry_id: str
    mesh: Mesh
    coordinate_unit: str
    material: Material
    fixed: np.ndarray
    prescribed: np.ndarray
    forces: np.ndarray

    def __post_init__(self):
        if not self.id or not self.geometry_id:
            raise ValueError("case id and geometry_id are required")
        pts = np.asarray(self.mesh.points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0 or not np.isfinite(pts).all():
            raise ValueError("expected a finite nonempty 3D nodal mesh")
        declared = self.mesh.units.get("coordinates")
        if declared and declared != self.coordinate_unit:
            raise ValueError("coordinate_unit disagrees with mesh.units['coordinates']")
        self.points = convert(pts, self.coordinate_unit, "m").copy()
        if not np.isfinite(self.points).all():
            raise ValueError("coordinates are not finite in SI")
        if self.mesh.poly is not None or not self.mesh.blocks:
            raise ValueError("only FE tetrahedral meshes are supported by this initial API")
        blocks = []
        for block in self.mesh.blocks:
            conn = np.asarray(block.conn)
            if block.type != "tetra" or conn.ndim != 2 or conn.shape[1] != 4:
                raise ValueError("only linear tetrahedra are supported; shells/other elements need an adapter")
            if not np.issubdtype(conn.dtype, np.integer):
                raise ValueError("connectivity must be integral")
            blocks.append(conn)
        cells = np.concatenate(blocks)
        if not len(cells) or cells.min() < 0 or cells.max() >= len(pts):
            raise ValueError("empty or invalid tetra connectivity")
        if len(np.unique(cells)) != len(pts):
            raise ValueError("mesh contains isolated nodes")
        if len(np.unique(np.sort(cells, axis=1), axis=0)) != len(cells):
            raise ValueError("duplicate tetrahedral elements")
        self.simplex = SimplexMesh(self.points, cells.copy())
        if not np.isfinite(self.simplex.cell_volumes).all():
            raise ValueError("nonfinite cell volumes")
        try:
            self.young = float(convert(self.material.properties["young_modulus"],
                                       self.material.units["young_modulus"], "Pa"))
            self.poisson = float(convert(self.material.properties["poisson_ratio"],
                                         self.material.units["poisson_ratio"], "1"))
        except KeyError as exc:
            raise ValueError("material requires young_modulus and poisson_ratio with units") from exc
        if not np.isfinite([self.young, self.poisson]).all() or self.young <= 0 or not -1 < self.poisson < .5:
            raise ValueError("isotropic elasticity requires E > 0 and -1 < nu < 0.5")
        shape = (len(pts), 3)
        fixed = np.asarray(self.fixed)
        if fixed.dtype != np.bool_ or fixed.shape != shape:
            raise ValueError("fixed must be boolean (N,3)")
        self.fixed = fixed.copy()
        self.prescribed = _array(self.prescribed, shape, "prescribed")
        self.forces = _array(self.forces, shape, "forces")
        if np.any(self.prescribed[~self.fixed] != 0):
            raise ValueError("prescribed values on free components must be zero")

    def features(self):
        """Extra per-node channels in EXTRA_CHANNELS order. No solver targets enter here."""
        return np.column_stack((np.full(len(self.points), self.young),
                                np.full(len(self.points), self.poisson),
                                self.fixed, self.prescribed, self.forces))

    def check_result(self, result: _StructuralResult):
        if len(result.displacement) != len(self.points):
            raise ValueError("result must be on the same ordered nodes as the case")

    def result_from_mesh(self, result_mesh: Mesh, *, stress_order: tuple[str, ...]):
        """Read nodal fields from an aligned CAE result mesh with explicit units/order.

        The result geometry must be undeformed and in the same coordinate unit
        as the case. Elemental stresses are intentionally not projected silently.
        """
        if tuple(sorted(stress_order)) != tuple(sorted(STRESS_COMPONENTS)):
            raise ValueError("declare the six stress components exactly once")
        coord_unit = result_mesh.units.get("coordinates")
        if coord_unit is None:
            raise ValueError("result coordinates need units")
        rp = convert(np.asarray(result_mesh.points, dtype=float), coord_unit, "m")
        if rp.shape != self.points.shape or not np.allclose(rp, self.points, rtol=0, atol=1e-12):
            raise ValueError("result mesh is not aligned with the undeformed case nodes")
        try:
            u = convert(np.asarray(result_mesh.point_data["displacement"], dtype=float),
                        result_mesh.units["displacement"], "m")
            s = convert(np.asarray(result_mesh.point_data["stress"], dtype=float),
                        result_mesh.units["stress"], "Pa")
        except KeyError as exc:
            raise ValueError("nodal displacement and stress with declared units are required") from exc
        if s.shape != (len(self.points), 6):
            raise ValueError("expected six nodal stress components")
        result = _StructuralResult(u, s[:, [stress_order.index(c) for c in STRESS_COMPONENTS]])
        self.check_result(result)
        return result



def _from_mesh(mesh, material=None, *, case_id="inference", geometry_id="inference"):
    """Internal discretization view built only from canonical CAE Mesh fields."""
    if material is None:
        try:
            material = Material.model_validate(mesh.source["material"])
        except KeyError as exc:
            raise ValueError("provide a pp.problem.Material or an explicit mesh.source material record") from exc
    try:
        coordinate_unit = mesh.units["coordinates"]
        fixed = mesh.point_data["fixed_dofs"]
        prescribed = convert(np.asarray(mesh.point_data["prescribed_displacement"], dtype=float),
                             mesh.units["prescribed_displacement"], "m")
        forces = convert(np.asarray(mesh.point_data["nodal_force"], dtype=float), mesh.units["nodal_force"], "N")
    except KeyError as exc:
        raise ValueError("mesh needs explicit fixed_dofs, prescribed_displacement, nodal_force and units") from exc
    return _StructuralCase(case_id, geometry_id, mesh, coordinate_unit, material, fixed, prescribed, forces)


def structural_inputs(mesh, material=None):
    """Raw SI point-field model inputs from the existing CAE Mesh, with no targets."""
    case = _from_mesh(mesh, material)
    return {"x": case.points[None].astype(np.float32), "extra": case.features()[None].astype(np.float32)}


def structural_field_sample(mesh, *, case_id, geometry_id, material=None):
    """Adapt canonical CAE Mesh (input fields and nodal target fields) to FieldSample."""
    from pinneapple_arena.fieldbench import FieldSample

    case = _from_mesh(mesh, material, case_id=case_id, geometry_id=geometry_id)
    order = tuple(mesh.source.get("stress_components", ()))
    result = case.result_from_mesh(mesh, stress_order=order)
    return FieldSample(id=case_id, points=case.points, values=result.channels(), extra=case.features(),
                       meta={"geometry_id": geometry_id, "fields": ["ux", "uy", "uz", *STRESS_COMPONENTS],
                             "units": ["m"] * 3 + ["Pa"] * 6, "extra_channels": list(EXTRA_CHANNELS)})
