import numpy as np
import pytest
from pinneapple.geometry_features import GraphFeatures


def test_graph_features():
    builder = GraphFeatures((0.,0.), 2.)
    points = [[0.,0.],[2.,0.]]
    edges = [[0,1],[1,0]]
    np.testing.assert_allclose(builder(points,edges), [[0,0,1,1],[1,0,1,1]])


def test_invalid_edges():
    with pytest.raises(ValueError):
        GraphFeatures((0.,0.),1.)([[0.,0.]], [[0],[2]])
