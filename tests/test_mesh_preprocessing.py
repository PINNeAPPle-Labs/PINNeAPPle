import numpy as np
import pytest
from pinneapple.mesh_preprocessing import mesh_edges, interpolate_grid


def test_triangle_edges():
    edges = mesh_edges([[0,1,2],[1,3,2]], n_points=4, cell_type="triangle")
    pairs = set(map(tuple, edges.T))
    assert len(pairs) == 10
    assert all((b,a) in pairs for a,b in pairs)
    with pytest.raises(ValueError):
        mesh_edges([[0,1,4]], n_points=4, cell_type="triangle")


def test_masked_linear_field():
    points = np.array([[0,0],[0,1],[1,0],[1,1]])
    axes = (np.linspace(0,1,3),)*2
    mask = np.ones((3,3), dtype=bool)
    mask[1,1] = False
    result = interpolate_grid(points, points.sum(axis=1)[:,None], axes, domain_mask=mask)
    assert result["coverage"] == 1
    assert np.isnan(result["fields"][1,1,0])
    assert result["fields"][2,2,0] == pytest.approx(2)
