import pytest
import torch
from pinneapple_data.aerozoo import weighted_mse, AeroZoo

def test_quadrature():
    assert weighted_mse(torch.tensor([[1., 0.], [3., 0.]]), torch.zeros(2, 2), torch.tensor([3., 1.])).item() == 3.

def test_invalid_weights():
    with pytest.raises(ValueError):
        weighted_mse(torch.ones(2), torch.zeros(2), torch.tensor([1., -1.]))

def test_split_filters():
    ds = AeroZoo.__new__(AeroZoo)
    ds.stable_only = True
    ds.splits = {"full_train": ["a", "b", "missing"]}
    ds.index = {"a": {"quality": {"solution_quality": "mean_stable"}},
                "b": {"quality": {"solution_quality": "mean_unstable"}}}
    assert ds.cases("full", "train") == ["a"]
