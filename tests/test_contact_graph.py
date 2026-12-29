import unittest

import numpy as np

from pinneapple_data.schema.ppf_graph import neighbors, predict, train


class TestContactGraph(unittest.TestCase):
    def test_hex_edges(self):
        a = neighbors(8, [("hexahedron", np.arange(8)[None])]).toarray()
        np.testing.assert_allclose(a.sum(1), 1)
        self.assertEqual(set(np.where(a[0])[0]), {1, 3, 4})

    def test_temporal_input(self):
        p = np.eye(3)
        blocks = [("triangle", np.array([[0, 1, 2]]))]
        u = np.arange(5)[:, None, None] * p
        model = train(p, blocks, [u], iterations=30)
        y = predict(p, blocks, u[:-1], model)
        self.assertEqual(y.shape, u[2:].shape)
        np.testing.assert_allclose(y[:1], predict(p, blocks, u[:2], model), atol=1e-10)
        self.assertTrue(np.isfinite(y).all())
        with self.assertRaises(ValueError):
            train(p, blocks, [u * 0])
