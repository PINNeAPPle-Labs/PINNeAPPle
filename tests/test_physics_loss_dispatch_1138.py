import pytest
import torch
from pinneapple_neural.trainer.losses import PhysicsLossHook


def test_prediction_hook_called_once():
    calls = []
    def fn(pred, batch):
        calls.append(pred)
        return pred.abs().mean()
    model = torch.nn.Linear(1, 1)
    pred = model(torch.ones(2, 1))
    loss = PhysicsLossHook(fn)(model, pred, {})["physics"]
    assert len(calls) == 1 and calls[0] is pred
    loss.backward()
    assert model.weight.grad is not None


def test_model_hook_called_once():
    calls = []
    model = torch.nn.Linear(1, 1)
    def fn(model, batch):
        calls.append(model)
        return model.weight.square().mean(), {"residual": 2.0}
    result = PhysicsLossHook(fn)(model, None, {})
    assert len(calls) == 1 and calls[0] is model
    assert result["physics_residual"].item() == 2.0


def test_original_type_error_propagates():
    calls = []
    def fn(model, batch):
        calls.append(model)
        raise TypeError("original physics failure")
    model = torch.nn.Linear(1, 1)
    with pytest.raises(TypeError, match="original physics failure"):
        PhysicsLossHook(fn)(model, None, {})
    assert len(calls) == 1


def test_explicit_signature():
    pred = torch.ones(2, 1)
    hook = PhysicsLossHook(lambda x, batch: x.mean(), signature="pred_batch")
    assert hook(torch.nn.Identity(), pred, {})["physics"].item() == 1
    with pytest.raises(ValueError):
        PhysicsLossHook(lambda x, batch: x, signature="invalid")


def test_module_and_wrapped_prediction():
    from types import SimpleNamespace
    class Loss(torch.nn.Module):
        def forward(self, pred, batch):
            return pred.square().mean()
    model = torch.nn.Linear(1, 1)
    pred = model(torch.ones(2, 1))
    result = PhysicsLossHook(Loss())(model, SimpleNamespace(pred=pred), {})
    result["physics"].backward()
    assert model.weight.grad is not None


def test_partial_prediction_callable():
    from functools import partial
    def fn(pred, batch, *, weight):
        return weight * pred.mean()
    hook = PhysicsLossHook(partial(fn, weight=2))
    assert hook(torch.nn.Identity(), torch.ones(2), {})["physics"].item() == 2


def test_ambiguous_signature_warning():
    with pytest.warns(DeprecationWarning, match="Ambiguous"):
        hook = PhysicsLossHook(lambda x, batch: x.weight.mean())
    model = torch.nn.Linear(1, 1)
    assert torch.equal(hook(model, None, {})["physics"], model.weight.mean())
