"""Checks independent of the NIST length targets."""
import math
import unittest

import numpy as np
from scipy.integrate import quad

from conduction_reference import ALPHA, AMBIENT, CP, RHO, SIGMA_M, GaussianConduction


class TestConductionReference(unittest.TestCase):
    def test_quadrature_against_direct_time_integral(self):
        v, x, y, z, power = .8, -.18e-3, .025e-3, .014e-3, 50.
        def kernel(t):
            s2=SIGMA_M**2+2*ALPHA*t
            h=((x+v*t)**2+y*y)/(2*s2)+z*z/(4*ALPHA*t)
            return 2*power*math.exp(-h)/(RHO*CP*math.sqrt(4*math.pi*ALPHA*t)*2*math.pi*s2)
        integral,_=quad(kernel,0.,.016,epsabs=1e-7,points=[1e-6,1e-5,1e-4,1e-3])
        estimate=GaussianConduction(v).temperature(x,y,z,absorbed_w=power)
        self.assertAlmostEqual(float(estimate),AMBIENT+integral,places=5)

    def test_ambient_symmetric_and_monotone_with_depth(self):
        r=GaussianConduction(.8)
        self.assertEqual(r.temperature(-.2e-3,absorbed_w=0),AMBIENT)
        z=np.array([0.,.01e-3,.1e-3])
        a=r.temperature(-.2e-3,.05e-3,z,absorbed_w=65.)
        b=r.temperature(-.2e-3,-.05e-3,z,absorbed_w=65.)
        np.testing.assert_array_equal(a,b)
        self.assertTrue(np.all(np.diff(a)<0.))

    def test_bracketed_lengths_increase_with_absorbed_power(self):
        r=GaussianConduction(.8)
        self.assertEqual(r.length_um(0.),0.)
        self.assertGreater(r.length_um(70.),r.length_um(65.))


if __name__=="__main__":
    unittest.main()
