"""Regression checks for the frozen-checkpoint scoring protocol."""
import unittest

import numpy as np

from check_power_proxy import proxy, sample, stats
from run_fno import block_average


class TestPowerProxy(unittest.TestCase):
    def test_uniform_normalization_removes_count_and_inlet_scale(self):
        for speed,rotors in [(8.,[[100,200]]),(12.,[[100,200],[120,250]])]:
            value,_,_=proxy(np.full((400,400),speed),np.array(rotors),1,16,8,speed)
            self.assertEqual(value,1.)

    def test_native_and_coarse_align_for_linear_field(self):
        u=np.broadcast_to(2+np.arange(400)[None,:]*.01,(400,400))
        p=np.array([[200,180],[320,220]])
        np.testing.assert_allclose(sample(u,p,1,16,8),sample(block_average(u),p,8,16,8),atol=1e-14)

    def test_rank_disagreement_detects_reversal(self):
        s=stats([.2,.3,.8],[.8,.3,.2])
        self.assertEqual(s["spearman"],-1.)
        self.assertEqual(s["pair_agreement"],0.)


if __name__=="__main__":
    unittest.main()
