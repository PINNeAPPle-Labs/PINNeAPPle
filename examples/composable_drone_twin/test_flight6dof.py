import unittest
import numpy as np
from flight6dof import Flight
class TestFlight(unittest.TestCase):
    def test_hover(self):
        f=Flight(); f.omega=f.hover_command()
        for _ in range(200): f.step(f.hover_command())
        np.testing.assert_allclose(f.pos,[0,0,1],atol=1e-10)
        np.testing.assert_allclose(f.rate,0,atol=1e-10)
        self.assertLess(f.energy,60)
    def test_imbalance(self):
        f=Flight(); f.omega=f.hover_command()
        c=f.hover_command(); c[0]*=.8
        for _ in range(20): f.step(c)
        self.assertGreater(np.linalg.norm(f.rate),0)
    def test_quaternion(self):
        f=Flight(); s=f.step([400,500,600,700])
        self.assertAlmostEqual(np.linalg.norm(s["quaternion"]),1)
