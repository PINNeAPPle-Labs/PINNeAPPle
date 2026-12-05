from types import SimpleNamespace
import pytest
from pinneapple.surrogate_model import SurrogateModel


def make_model():
    row = {"case_id": "test"}
    dataset = SimpleNamespace(partitions={"test": [row]}, normalizer=object())
    adapter = SimpleNamespace(
        predict_case=lambda model, row, normalizer: ([2.], [1.]),
        evaluate=lambda model, **kwargs: {"rmse": 1.})
    return SurrogateModel("gnn", object(), adapter, dataset, {"rmse": 1.}, 42)


def test_prediction_and_evaluation():
    model = make_model()
    assert model.predict({"case_id": "test"}) == [2.]
    assert model.evaluate() == {"rmse": 1.}
    assert model.info()["architecture"] == "gnn"


def test_missing_verification_coverage():
    model = make_model()
    with pytest.raises(ValueError, match="held-out"):
        model.verify(builder=lambda *args: [])
    assert model.verification_status == "NOT_EVALUATED"
