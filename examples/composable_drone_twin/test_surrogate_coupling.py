import unittest
import numpy as np
from flight6dof import Flight
class TestCoupling(unittest.TestCase):
    def test_reference_parity(self):
        a=Flight(); b=Flight(rotor_model=lambda w:np.column_stack((1.1e-5*w*w,1.5e-7*w*w)))
        for _ in range(100):
            x=a.step([500,510,520,530]); y=b.step([500,510,520,530])
        for key in x: np.testing.assert_allclose(x[key],y[key])
    def test_bad_model(self):
        f=Flight(rotor_model=lambda w:np.full((4,2),-1))
        with self.assertRaises(ValueError):f.step([500]*4)
