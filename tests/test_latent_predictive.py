"""The latent-predictive (JEPA-style) architecture: shapes, guards and no leakage."""
from __future__ import annotations

import pytest
import torch

from pinneapple_neural.architectures.latent_predictive import (
    LatentPredictiveConfig,
    LatentPredictiveModel,
)


def _batch(batch: int = 8, length: int = 6, features: int = 4, seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(batch, length, features, generator=generator)


def test_encode_returns_the_declared_latent_dimension():
    model = LatentPredictiveModel(LatentPredictiveConfig(latent_dim=16, hidden_dim=32), in_dim=4)
    z = model.encode(_batch())
    assert z.shape == (8, 16)
    assert torch.isfinite(z).all()


def test_forward_returns_every_loss_component_and_a_finite_total():
    model = LatentPredictiveModel(LatentPredictiveConfig(latent_dim=16, hidden_dim=32), in_dim=4)
    out = model(context=_batch(), target=_batch(seed=1))
    for value in (out.loss, out.prediction_loss, out.variance_loss, out.covariance_loss):
        assert torch.isfinite(value)
    assert torch.allclose(out.loss, out.prediction_loss
                          + model.config.variance_weight * out.variance_loss
                          + model.config.covariance_weight * out.covariance_loss)


def test_target_encoder_receives_no_gradients():
    model = LatentPredictiveModel(LatentPredictiveConfig(latent_dim=8, hidden_dim=16), in_dim=3)
    out = model(context=_batch(features=3), target=_batch(features=3, seed=2))
    out.loss.backward()
    assert all(p.grad is None for p in model.target.parameters())
    assert any(p.grad is not None for p in model.online.parameters())


def test_update_target_moves_the_target_encoder_towards_the_online_one():
    model = LatentPredictiveModel(LatentPredictiveConfig(latent_dim=8, hidden_dim=16, ema=0.5),
                                  in_dim=3)
    with torch.no_grad():
        for parameter in model.online.parameters():
            parameter.add_(1.0)
    before = [p.detach().clone() for p in model.target.parameters()]
    model.update_target()
    after = list(model.target.parameters())
    for old, new in zip(before, after):
        assert not torch.equal(old, new)
        # decay 0.5 means exactly halfway between the old target and the online value
        assert torch.allclose(new, old * 0.5 + (old + 1.0) * 0.5, atol=1e-5)


def test_variance_term_punishes_a_collapsed_embedding():
    model = LatentPredictiveModel(LatentPredictiveConfig(latent_dim=6, hidden_dim=16), in_dim=2)
    collapsed = torch.ones(32, 6)
    spread = torch.randn(32, 6)
    assert float(model._variance_term(collapsed)) > float(model._variance_term(spread))


def test_covariance_term_punishes_redundant_coordinates():
    model = LatentPredictiveModel(LatentPredictiveConfig(latent_dim=4, hidden_dim=8), in_dim=2)
    base = torch.randn(64, 1)
    redundant = torch.cat([base, base, base, base], dim=1)
    independent = torch.randn(64, 4)
    assert float(model._covariance_term(redundant)) > float(model._covariance_term(independent))


def test_forward_without_target_is_a_pure_embedding():
    model = LatentPredictiveModel(LatentPredictiveConfig(latent_dim=8, hidden_dim=16), in_dim=3)
    out = model(context=_batch(features=3))
    assert float(out.loss) == 0.0
    assert out.predicted.shape == (8, 8)


def test_bad_shapes_and_configs_are_rejected():
    with pytest.raises(ValueError):
        LatentPredictiveConfig(ema=1.0)
    with pytest.raises(ValueError):
        LatentPredictiveConfig(latent_dim=1)
    model = LatentPredictiveModel(LatentPredictiveConfig(latent_dim=8, hidden_dim=16), in_dim=3)
    with pytest.raises(ValueError):
        model.encode(torch.randn(4, 3))


def test_describe_reports_parameter_counts_and_that_target_is_frozen():
    model = LatentPredictiveModel(LatentPredictiveConfig(latent_dim=8, hidden_dim=16), in_dim=3)
    described = model.describe()
    assert described["parameters_online"] > 0
    assert described["target_trainable"] is False
    assert described["config"]["latent_dim"] == 8
