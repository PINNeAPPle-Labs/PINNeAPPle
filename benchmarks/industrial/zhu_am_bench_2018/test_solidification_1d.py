"""Data-free checks of the reference and hard constraints."""
import unittest

import numpy as np
import torch
from solidification_1d import (
    COLD,
    DT,
    HOT,
    LIMIT,
    MELT,
    PAPER_COEFF,
    SCALE,
    SimilarityPINN,
    reference,
)


class TestSolidificationReference(unittest.TestCase):
    def test_independent_root_matches_reported_coefficient(self):
        front, field, flux = reference()
        self.assertAlmostEqual(front * SCALE, PAPER_COEFF, delta=1e-6)
        self.assertLess(abs(flux), 1e-7)
        self.assertAlmostEqual(COLD + DT*field(np.array(front)), MELT, places=7)
        np.testing.assert_allclose(COLD + DT*field(np.array([-LIMIT,LIMIT])), [COLD,HOT], atol=1e-6)

    def test_model_enforces_interfacial_temperature_without_training(self):
        model = SimilarityPINN().double()
        nodes=torch.tensor([[0.],[1.]], dtype=torch.float64)
        states = model.states()
        ends=[model.field(i,nodes,lo,hi).detach().numpy().ravel() for i,(_,_,lo,hi) in enumerate(states)]
        self.assertEqual(ends[0][-1],ends[1][0])
        self.assertEqual(ends[1][-1],ends[2][0])


if __name__=="__main__":
    unittest.main()
