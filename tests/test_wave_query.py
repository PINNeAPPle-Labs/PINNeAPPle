import json
import unittest

import numpy as np

import pinneapple as pp
from pinneapple_analysis.colliding_waves import fit_polarization, march, polarization


class WaveQueryTests(unittest.TestCase):
    def test_refinement(self):
        errors = []
        for n in (16, 32, 64):
            grid, field = march(0.5, n)
            exact = polarization(grid[:, None], grid)
            errors.append(np.max(abs(field-exact)))
        self.assertTrue(all(3.9 < a/b < 4.1 for a, b in zip(errors, errors[1:])))
        net = fit_polarization()
        shifted = (np.arange(63) + 0.37) / 126
        u, v = shifted[:, None], shifted
        self.assertLess(np.max(abs(net(u, v) - polarization(u, v))), 1e-5)
        self.assertLess(np.max(abs(net(grid[:, None], grid)-exact)), 1e-5)
        np.testing.assert_allclose(net(grid, 0), 2*np.arctanh(grid))
        with self.assertRaises(ValueError):
            net(.6, .1)

    def test_queries(self):
        self.assertEqual(pp.ask("resolva x^2 = 4")["result"], "{-2, 2}")
        self.assertEqual(pp.ask("solve x^2 = -1")["result"], "EmptySet")
        self.assertEqual(pp.ask("derivada de sen(x)")["result"], "cos(x)")
        self.assertEqual(pp.ask("integrate x^2")["result"], "C + x**3/3")
        wave = pp.ask("colisão de ondas 0.2 0.3")
        self.assertEqual(wave["result"], pp.ask("wave collision 0.2 0.3")["result"])
        json.dumps(wave, allow_nan=False)

    def test_rejections(self):
        for query in ("derive x.__class__", "derive open(1)", "solve x^999=1",
                      "integral 1/x", "derive (x^8)^8", "khan-penrose 0.8 0.8"):
            with self.assertRaises(ValueError):
                pp.ask(query)

    def test_notebook(self):
        for query in ("resolva x^2=4", "derive sin(x)", "integral 2", "wave collision 0.2 0.3"):
            answer = pp.ask(query)
            self.assertIn("<svg", answer._repr_html_())
            self.assertEqual(len(answer["plot"]["y"]), 101)
            json.dumps(answer, allow_nan=False)

    def test_comparison(self):
        answer = pp.ask("compare ondas")
        fd, net = answer["metrics"]
        self.assertLess(fd["max_abs"], 0.001)
        self.assertLess(net["max_abs"], 1e-5)
        self.assertEqual(answer._repr_html_().count("<polyline"), 2)
        self.assertEqual(len(answer["plot"]["second"]), 63)
        json.dumps(answer, allow_nan=False)
