import unittest
import numpy as np
from pinneapple_systems.digital_twin.mmhx_benchmark import split, groups


class SplitTest(unittest.TestCase):
    def test_coverage(self):
        cases = np.array([(w,l,o,k) for w in (1,2,3) for l in (6,8,10)
                          for o in range(1,12) for k in (16,320)])
        labels = np.array([split(l,o) for _,l,o,_ in cases])
        self.assertEqual(dict(zip(*np.unique(labels,return_counts=True))),
                         dict(train=168,validation=12,original=6,blind=12))
        for row, ids in zip(cases,groups(cases,labels=="train")):
            self.assertGreaterEqual(len(ids),9)
            self.assertTrue((labels[ids]=="train").all())
            self.assertTrue((cases[ids][:,[0,1,3]]==row[[0,1,3]]).all())
