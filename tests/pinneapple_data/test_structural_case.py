"""Common CAE mesh and physics verification on an analytic static traction case."""
import unittest

import numpy as np

from pinneapple_core.ontology import Material
from pinneapple_data.cae.model import CellBlock, Mesh
from pinneapple_data.cae.static_fields import structural_inputs
from pinneapple_veriphysics.surrogate_gates import run_structural_gates


def affine_mesh(length=1.):
    x = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]) * length
    material = Material(name="synthetic", properties={"young_modulus": 2., "poisson_ratio": .25},
                        units={"young_modulus": "GPa", "poisson_ratio": "1"})
    u = x * np.array([.001, -.00025, -.00025])
    stress = np.tile([2e6, 0., 0., 0., 0., 0.], (4, 1))
    fixed = np.broadcast_to(x[:, :1] == 0, x.shape).copy()
    force = np.zeros((4, 3))
    force[1, 0] = 2e6 * length**2 / 6
    return Mesh(x, [CellBlock("tetra", np.array([[0, 1, 2, 3]]))],
                point_data={"fixed_dofs": fixed, "prescribed_displacement": np.where(fixed, u, 0.),
                            "nodal_force": force, "displacement": u, "stress": stress},
                units={"coordinates": "m", "prescribed_displacement": "m", "nodal_force": "N",
                       "displacement": "m", "stress": "Pa"},
                source={"material": material.model_dump(), "stress_components": ["xx", "yy", "zz", "xy", "yz", "xz"]})


TOL = dict(bc_atol_m=1e-12, equilibrium_rtol=1e-10, constitutive_rtol=1e-10,
           displacement_rtol=1e-10, stress_rtol=1e-10)


class TestStructuralCase(unittest.TestCase):
    def test_affine_and_bad_predictions(self):
        mesh = affine_mesh()
        audit = run_structural_gates(mesh, mesh, reference=mesh, **TOL)
        self.assertEqual(audit.status, "pass")
        self.assertEqual(audit.coverage, 1.)
        self.assertEqual(len(run_structural_gates(mesh, mesh, **TOL).not_run), 2)
        u, stress = mesh.point_data["displacement"], mesh.point_data["stress"]
        bad = np.column_stack((u, 2 * stress))
        checks = {r.name: r.status for r in run_structural_gates(mesh, bad, reference=mesh, **TOL).results}
        self.assertEqual(checks["free_dof_equilibrium_relative"], "fail")
        self.assertEqual(checks["constitutive_relative"], "fail")
        self.assertEqual(checks["stress_relative_l2"], "fail")
        wrong_bc = np.column_stack((u + 1e-4, stress))
        self.assertIn("prescribed_displacement_m", [r.name for r in
                      run_structural_gates(mesh, wrong_bc, reference=mesh, **TOL).failed])

    def test_inputs_units_and_no_target_leakage(self):
        mesh = affine_mesh()
        raw = structural_inputs(mesh)
        self.assertEqual(raw["extra"].shape, (1, 4, 11))
        self.assertEqual(raw["extra"][0, 0, 0], 2e9)
        mesh.point_data["stress"] *= 10
        np.testing.assert_array_equal(structural_inputs(mesh)["extra"], raw["extra"])
        mesh.point_data["nodal_force"] /= 1000
        mesh.units["nodal_force"] = "kN"
        np.testing.assert_allclose(structural_inputs(mesh)["extra"], raw["extra"])


if __name__ == "__main__":
    unittest.main()
