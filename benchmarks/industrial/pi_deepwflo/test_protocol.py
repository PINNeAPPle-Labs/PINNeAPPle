"""Regression tests for array aggregation and leakage-free layout splits."""
import unittest

import numpy as np

from run_fno import block_average, score, split


class TestProtocol(unittest.TestCase):
    def test_block_average_preserves_uniform_field(self):
        np.testing.assert_array_equal(block_average(np.ones((400,400))*3),np.ones((50,50))*3)

    def test_split_never_separates_duplicate_layouts(self):
        groups=[str(i//2) for i in range(32)]
        parts=split(groups)
        self.assertEqual(sum(map(len,parts)),len(groups))
        sets=[{groups[i] for i in p} for p in parts]
        for k in range(len(sets)):
            for j in range(k+1,len(sets)):
                self.assertFalse(sets[k]&sets[j])

    def test_perfect_prediction_scores_zero(self):
        u=np.linspace(-.3,.02,9).reshape(1,1,3,3)
        y=np.concatenate((u,-u),axis=1)
        s=score(y,y,np.array([12.]))
        self.assertEqual(s["u_rmse_m_s"],0.)
        self.assertEqual(s["wake_u_rmse_m_s"],0.)
        self.assertEqual(s["u_deficit_r2"],1.)


if __name__=="__main__":
    unittest.main()
