import json
import math
import unittest

import numpy as np

import pinneapple as pp


class ScientificAnswers(unittest.TestCase):
    def test_conversions(self):
        for query, expected in [
            ("converta 2,5 MPa para bar", 25), ("convert 1 mPa to Pa", .001),
            ("convert 36 km/h to m/s", 10), ("converta 25 °C em K", 298.15),
            ("convert 1 kWh to J", 3600000),
        ]:
            self.assertAlmostEqual(pp.ask(query)["result"], expected)

    def test_constants(self):
        self.assertEqual(pp.ask("constant c")["result"], 299792458)
        self.assertGreater(pp.ask("constante G")["uncertainty"], 0)
        for key in "c G h hbar k_B N_A e m_e m_p alpha epsilon_0 mu_0".split():
            json.dumps(pp.ask("constant "+key), allow_nan=False)

    def test_matrices(self):
        self.assertEqual(pp.ask("det [[2,1],[1,2]]")["result"], 3)
        self.assertEqual(pp.ask("inversa [[2,0],[0,3]]")["result"], "[[1/2, 0], [0, 1/3]]")
        self.assertEqual(pp.ask("autovalores [[2,1],[1,2]]")["eigenvalues"], ["1", "3"])
        self.assertEqual(pp.ask("eigenvalues [[2,1],[0,2]]")["eigenvalues"], ["2", "2"])
        self.assertCountEqual(pp.ask("eigenvalues [[0,1],[-1,0]]")["eigenvalues"], ["I", "-I"])

    def test_trajectory(self):
        a = pp.ask("EDO dx/dt=x*(1-x); x(0)=0.1; t=10")
        grid = np.array(a["plot"]["x"])
        np.testing.assert_allclose(a["plot"]["y"], 1/(1+9*np.exp(-grid)), rtol=1e-8)
        self.assertAlmostEqual(pp.ask("ode dx/dt=-x; x(0)=1; t=2")["result"], math.exp(-2))

    def test_reject(self):
        for q in ["convert 2 m to s", "constant g", "inverse [[1,1],[1,1]]",
                  "det [[1,2]]", "det [[true]]", "det [[1.0]]", "convert 1e999 Pa to bar",
                  "ode dx/dt=x^2; x(0)=1; t=2", "ode dx/dt=sin(x); x(0)=1; t=2"]:
            with self.subTest(q=q), self.assertRaises(ValueError):
                pp.ask(q)
