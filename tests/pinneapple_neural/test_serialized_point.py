"""Neural architecture contract; needs the base PyTorch dependency."""
import unittest

import torch

from pinneapple_neural.architectures.serialized_point import SerializedPointRegressor


class TestSerializedPoint(unittest.TestCase):
    def test_per_point_mask_permutation_gradient(self):
        torch.manual_seed(7)
        model = SerializedPointRegressor(extra_dim=11, out_dim=9, width=16, heads=4, patch_size=4, depth=1, voxel_size=.25)
        x = torch.rand(2, 11, 3)
        extra = torch.randn(2, 11, 11)
        mask = torch.ones(2, 11, dtype=torch.bool)
        mask[0, 7:] = False
        with torch.no_grad():
            y = model(x, extra=extra, mask=mask)
            self.assertEqual(y.shape, (2, 11, 9))
            self.assertTrue(torch.isfinite(y).all())
            self.assertTrue((y[~mask] == 0).all())
            standalone = model(x[:1, :7], extra=extra[:1, :7])
            torch.testing.assert_close(y[0, :7], standalone[0])
            permutation = torch.randperm(11)
            p = model(x[:, permutation], extra=extra[:, permutation], mask=mask[:, permutation])
            torch.testing.assert_close(p[:, torch.argsort(permutation)], y, atol=2e-6, rtol=2e-5)
            changed = model(x, extra=extra + 1, mask=mask)
            self.assertFalse(torch.allclose(y[mask], changed[mask]))
        model(x, extra=extra, mask=mask)[mask].square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_wrong_conditioning_rejected(self):
        net = SerializedPointRegressor(width=16, heads=4)
        with self.assertRaisesRegex(ValueError, "conditioning"):
            net(torch.randn(1, 4, 3))


if __name__ == "__main__":
    unittest.main()
