"""Synthetic affine solution and deliberately broken fields; no external data."""
import unittest

import numpy as np

from pinneapple_core.ontology import Material
from pinneapple_data.cae.model import CellBlock, Mesh
from pinneapple_data.structural_case import StructuralCase, StructuralResult, check_splits
from pinneapple_physics.solid.static_field_checks import validate_static


def affine_case(cid="a", geometry_id="g", length=1.):
    x = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]) * length
    mesh = Mesh(x, [CellBlock("tetra", np.array([[0, 1, 2, 3]]))], units={"coordinates": "m"})
    material = Material(name="synthetic", properties={"young_modulus": 2., "poisson_ratio": .25},
                        units={"young_modulus": "GPa", "poisson_ratio": "1"})
    # Uniform uniaxial tension of 2 MPa: u_x = epsilon*x and lateral Poisson contraction.
    u = x * np.array([.001, -.00025, -.00025])
    stress = np.tile([2e6, 0., 0., 0., 0., 0.], (4, 1))
    fixed = np.broadcast_to(x[:, :1] == 0, x.shape).copy()
    force = np.zeros((4, 3))
    # For a unit right tetrahedron, internal x-force at vertex 1 is sigma_xx * V = sigma_xx/6.
    # Other free components receive no force. The x=0 vertices carry the reactions.
    force[1, 0] = 2e6 * length**2 / 6
    case = StructuralCase(cid, geometry_id, mesh, "m", material, fixed, np.where(fixed, u, 0.), force)
    return case, StructuralResult(u, stress)


TOL = dict(bc_atol_m=1e-12, equilibrium_rtol=1e-10, constitutive_rtol=1e-10,
           displacement_rtol=1e-10, stress_rtol=1e-10)


class TestStructuralCase(unittest.TestCase):
    def test_affine_and_bad_predictions(self):
        case, exact = affine_case()
        audit = validate_static(case, exact, reference=exact, **TOL)
        self.assertEqual(audit["decision"], "CHECKS_PASSED")
        self.assertFalse(audit["certified"])
        self.assertAlmostEqual(exact.von_mises[0], 2e6)
        self.assertEqual(validate_static(case, exact, **TOL)["decision"], "REVIEW")
        bad = StructuralResult(exact.displacement, 2 * exact.stress)
        checks = validate_static(case, bad, reference=exact, **TOL)["checks"]
        self.assertEqual(checks["free_dof_equilibrium_relative"]["status"], "FAIL")
        self.assertEqual(checks["constitutive_relative"]["status"], "FAIL")
        self.assertEqual(checks["stress_relative_l2"]["status"], "FAIL")
        wrong_bc = StructuralResult(exact.displacement + 1e-4, exact.stress)
        self.assertEqual(validate_static(case, wrong_bc, reference=exact, **TOL)
                         ["checks"]["prescribed_displacement_m"]["status"], "FAIL")

    def test_contract_and_splits(self):
        a, truth = affine_case()
        b, _ = affine_case("b", "g")
        c, _ = affine_case("c", "h", length=2.)
        with self.assertRaisesRegex(ValueError, "leakage"):
            check_splits([a, b, c], {"train": ["a"], "val": ["b"], "test": ["c"]})
        d, _ = affine_case("d", "i", length=3.)
        check_splits([a, c, d], {"train": ["a"], "val": ["c"], "test": ["d"]})
        self.assertEqual(a.features().shape, (4, 11))
        self.assertEqual(a.young, 2e9)
        result_mesh = Mesh(a.points, units={"coordinates": "m", "displacement": "mm", "stress": "MPa"},
                           point_data={"displacement": truth.displacement * 1000,
                                       "stress": truth.stress[:, [0, 1, 2, 4, 3, 5]] / 1e6})
        loaded = a.result_from_mesh(result_mesh, stress_order=("xx", "yy", "zz", "yz", "xy", "xz"))
        np.testing.assert_allclose(loaded.channels(), truth.channels())
        with self.assertRaisesRegex(ValueError, "same ordered nodes"):
            a.check_result(StructuralResult(np.zeros((3, 3)), np.zeros((3, 6))))


if __name__ == "__main__":
    unittest.main()
