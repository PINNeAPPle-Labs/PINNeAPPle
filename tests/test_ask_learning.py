import json
import unittest

import numpy as np

import pinneapple as pp
from pinneapple_veriphysics.critical_events import record_dynamics
from pinneapple_veriphysics.ledger import EvidenceLedger


class LearningTests(unittest.TestCase):
    def test_replay(self):
        answer = pp.ask("pinn calor alpha=0.01 t=1")
        model = json.loads(json.dumps(answer["model"], allow_nan=False))
        w, b, weights = map(np.array, (model["w"], model["bias"], model["output"]))
        for s in [0, .317, 1]:
            a = model["initial"] + s*np.tanh(w*s+b) @ weights
            exact = model["initial"] * np.exp(-.01*s*(np.pi*np.array(model["modes"]))**2)
            np.testing.assert_allclose(a, exact, atol=1e-7)
        self.assertEqual(answer["numerical_status"], "PASS")
        self.assertAlmostEqual(answer["plot"]["second"][64], pp.ask("heat alpha=0.01 t=1")["result"])

    def test_inverse_holdout(self):
        q = "diffusivity dt=2 [8,4,2,"
        good = pp.ask(q+"1]")
        bad = pp.ask(q+"4]")
        self.assertAlmostEqual(good["result"], np.log(2)/(2*np.pi**2))
        self.assertEqual(good["result"], bad["result"])
        self.assertEqual(good["numerical_status"], "PASS")
        self.assertEqual(bad["numerical_status"], "REVIEW")

    def test_discover(self):
        entry = record_dynamics(EvidenceLedger(), "sindy logística")
        self.assertTrue(entry.valid and entry.passed)
        self.assertEqual(set(entry.outputs["terms"]), {"x", "x*x"})
        self.assertEqual(entry.outputs["plot"]["y"][0], .25)

    def test_rejections(self):
        for q in ["pinn heat alpha=2 t=1", "pinn heat alpha=0 t=1", "sindy unknown",
                  "diffusivity dt=1 [1,1,1,1]", "difusividade dt=1 [4,3,0,1]",
                  "diffusivity dt=0 [4,3,2,1]", "diffusivity dt=1 [3,2,1]"]:
            with self.subTest(q=q), self.assertRaises(ValueError):
                pp.ask(q)
