from unittest.mock import patch
import pytest
from pinneapple import surrogate


def test_fit_delegates_without_mutating_config():
    config = {"architecture": {"family": "mlp"}}
    with patch.object(surrogate, "pipeline") as factory:
        assert surrogate.fit(config, architecture="fno") is factory.return_value.run.return_value
        factory.assert_called_once_with({"architecture": {"family": "fno"}})
    assert config["architecture"]["family"] == "mlp"


def test_benchmark_candidates():
    with patch.object(surrogate, "pipeline") as factory:
        surrogate.benchmark({}, architectures=["mlp", "fno"])
        factory.assert_called_once_with({"architecture": {"family": "auto", "candidates": ("mlp", "fno")}})


@pytest.mark.parametrize("names", [[], ["mlp", "mlp"], "mlp"])
def test_invalid_candidates(names):
    with pytest.raises((TypeError, ValueError)):
        surrogate.benchmark({}, architectures=names)
