import unittest

import numpy as np

from pinneapple_simulation.numerical_solvers.native_laminar_pipe import solve_laminar_pipe


class TestLaminarPipe(unittest.TestCase):
    def test_independent_reference_and_refinement(self):
        for reynolds in (50, 783, 1329, 1773):
            with self.subTest(reynolds=reynolds):
                errs = []
                for n in (8, 16, 32, 64):
                    result = solve_laminar_pipe(reynolds, n)
                    # Analytic solution for verification only; never enters solve.
                    exact_u = 2 * (1 - 4 * result.radius_over_diameter**2)
                    exact_f = 64 / reynolds
                    errs.append(abs(result.darcy_friction_factor - exact_f) / exact_f)
                    self.assertLess(
                        np.linalg.norm(result.axial_velocity_over_bulk-exact_u)
                        / np.linalg.norm(exact_u), 0.03
                    )
                    self.assertLess(abs(result.bulk_velocity_dimensionless - 1), 1e-12)
                    self.assertLess(result.relative_momentum_residual, 1e-8)
                    self.assertLess(result.relative_wall_force_balance, 1e-8)
                    self.assertLess(result.relative_work_balance, 1e-8)
                self.assertTrue(np.all(np.diff(errs) < 0))
                self.assertLess(errs[-1], 5e-4)

    def test_reject_out_of_scope(self):
        for reynolds in (0, -1, 1800, 2300, np.nan):
            with self.subTest(reynolds=reynolds), self.assertRaises(ValueError):
                solve_laminar_pipe(reynolds)

    def test_reject_invalid_grid(self):
        for cells in (3, 4097, 8.5, True):
            with self.subTest(cells=cells), self.assertRaises(ValueError):
                solve_laminar_pipe(100, cells)


if __name__ == "__main__":
    unittest.main()
