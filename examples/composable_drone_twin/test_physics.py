import unittest
import math
from physics import Drone, Rotor

class TestDrone(unittest.TestCase):
    def test_hover(self):
        d=Drone(z=2.)
        w=math.sqrt(d.mass*9.81/(4*d.rotors[0].k_thrust))
        for r in d.rotors: r.omega=w
        for _ in range(100): s=d.step([w]*4,.01)
        self.assertAlmostEqual(s["z_m"],2.,places=8)
        self.assertLess(s["soc"],1.)
    def test_ground(self):
        d=Drone()
        self.assertEqual(d.step([0]*4,.01)["z_m"],0.)
    def test_rotor_scaling(self):
        r=Rotor(omega=100.)
        t=r.thrust()
        r.omega*=2
        self.assertAlmostEqual(r.thrust(),4*t)
    def test_bad_input(self):
        with self.assertRaises(ValueError): Drone().step([0],.01)

if __name__=="__main__": unittest.main()
