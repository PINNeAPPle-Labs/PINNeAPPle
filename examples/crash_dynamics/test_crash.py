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
    def test_invalid_material(self):
        with self.assertRaises(ValueError): reference([0],0,rho=0)
        with self.assertRaises(ValueError): solve(E=-1)
    def test_invalid_mesh(self):
        import tempfile
        from pathlib import Path
        from pipeline import load_case
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"case.npz"
            np.savez(p,time=[0.,1.],coordinates=np.zeros((2,2)),displacement=np.zeros((2,2,3)),stress=np.zeros(2),plastic_strain=np.zeros(2),absorbed_energy=np.zeros(2),force=np.zeros(2))
            with self.assertRaises(ValueError): load_case(p)
if __name__=="__main__": unittest.main()
