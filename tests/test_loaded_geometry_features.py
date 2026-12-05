import pytest
from pinneapple.surrogate_artifacts import LoadedSpatialModel
from pinneapple import geometry_inputs


def test_restored_features(monkeypatch):
    model = LoadedSpatialModel(None, None, {"architecture": "gnn",
        "graph_features": {"origin": [0.,0.], "length_scale": 2.}}, "cpu")
    monkeypatch.setattr(geometry_inputs, "predict_mesh",
        lambda model, path, feature_builder: feature_builder([[0.,0.],[2.,0.]], [[0,1],[1,0]]))
    result = model.predict_mesh("example.msh")
    assert result.shape == (2,4)
    assert result[1,0] == 1.


def test_missing_feature_metadata():
    model = LoadedSpatialModel(None, None, {"architecture": "gnn"}, "cpu")
    with pytest.raises(ValueError, match="feature specification"):
        model.predict_mesh("example.msh")
