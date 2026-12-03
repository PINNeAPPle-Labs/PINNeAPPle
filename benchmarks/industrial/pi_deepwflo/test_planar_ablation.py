"""Tests for the discrete planar target (do not imply three-dimensional physics)."""
import unittest

import torch

from ablate_planar import planar_difference


class TestPlanarDifference(unittest.TestCase):
    def test_constant_field(self):
        self.assertTrue(torch.equal(planar_difference(torch.ones(2,6,7)),torch.zeros(4,5)))

    def test_axis_convention_and_cancellation(self):
        y,x=torch.meshgrid(torch.arange(6.),torch.arange(7.),indexing="ij")
        torch.testing.assert_close(planar_difference(torch.stack((2*x,3*y))),torch.full((4,5),5.))
        torch.testing.assert_close(planar_difference(torch.stack((x,-y))),torch.zeros(4,5))

    def test_gradient_flows_through_both_velocity_channels(self):
        a=torch.zeros(1,2,7,7,requires_grad=True)
        target=torch.zeros(1,2,7,7)
        target[:,0,3,3]=1.
        target[:,1,4,4]=1.
        loss=planar_difference(a-target).square().mean()
        loss.backward()
        self.assertTrue(bool((a.grad[0,0]!=0).any()))
        self.assertTrue(bool((a.grad[0,1]!=0).any()))


if __name__=="__main__":
    unittest.main()
