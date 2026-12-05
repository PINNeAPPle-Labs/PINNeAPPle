import numpy as np
import pytest
from pinneapple.field_preprocessing import Normalizer, prepare_fields


def test_train_only_normalization():
    train = np.array([[1., 4.], [3., 4.]])
    norm = Normalizer.fit([train])
    test = np.array([[100., 4.]])
    np.testing.assert_allclose(norm.mean, [2., 4.])
    np.testing.assert_allclose(norm.inverse(norm.transform(test)), test)
    np.testing.assert_allclose(norm.transform(train).mean(0), 0.)


@pytest.mark.parametrize("architecture", ["fno", "unet"])
def test_grid(architecture):
    assert prepare_fields(architecture, np.zeros((8, 9, 2)))["fields"].shape == (2, 8, 9)


def test_graph():
    x = np.zeros((3, 2))
    assert prepare_fields("gnn", x, coordinates=x, edges=[[0, 1], [1, 2]])["representation"] == "graph"
    with pytest.raises(ValueError):
        prepare_fields("gnn", x, coordinates=x, edges=[[0], [3]])


def test_pinn_requires_physics():
    x = np.zeros((3, 2))
    with pytest.raises(ValueError):
        prepare_fields("pinn", x, coordinates=x)
