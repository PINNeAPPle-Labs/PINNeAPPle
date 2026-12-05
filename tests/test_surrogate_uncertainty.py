import numpy as np
import pytest
from pinneapple.surrogate_uncertainty import ensemble_predict


class Member:
    architecture = "gnn"
    def __init__(self, value, digest):
        self.value = value
        self.metadata = {"weights_sha256": digest, "config": {"node_in_dim": 2}}
    def predict(self, inputs, **kwargs):
        return np.full((2,1), self.value)


def test_disagreement():
    result = ensemble_predict([Member(1,"a"),Member(3,"b")], None)
    np.testing.assert_allclose(result["mean"], 2)
    np.testing.assert_allclose(result["std"], np.sqrt(2))
    assert not result["calibrated"]


def test_duplicate_weights():
    with pytest.raises(ValueError, match="Distinct"):
        ensemble_predict([Member(1,"a"),Member(3,"a")], None)
