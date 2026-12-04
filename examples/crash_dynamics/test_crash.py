import unittest
import numpy as np
from elastic_impact import reference,run
from numerical import solve
class TestElastic(unittest.TestCase):
    def test_energy(self):
        self.assertTrue(run()["analytical_self_check_pass"])
    def test_domain(self):
        with self.assertRaises(ValueError): reference([0],1)
    def test_solver(self):
        x,t,u,v,s=solve()
        self.assertTrue(np.isfinite(s).all())
        self.assertEqual(x.shape,u.shape)
        truth=reference(x,t)
        self.assertLess(np.linalg.norm(u-truth[0])/np.linalg.norm(truth[0]),.05)
if __name__=="__main__": unittest.main()
