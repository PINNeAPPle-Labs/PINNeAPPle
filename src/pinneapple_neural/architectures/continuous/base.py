"""Base classes for continuous-time dynamics models."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

#: The elementwise activations :func:`input_gradient` can differentiate, keyed by type and reading the layer's output:
#: ``tanh'(y) = 1 - y**2``, ``sigmoid'(y) = y (1 - y)`` and ``relu'(y) = 1 where y > 0``. Each one's derivative is a
#: function of its own output, which is what lets the rule stay a lambda over what the forward pass already computed.
_ACTIVATION_DERIVATIVE: dict[type, Callable[[torch.Tensor], torch.Tensor]] = {
    nn.Tanh: lambda y: 1.0 - y * y,
    nn.Sigmoid: lambda y: y * (1.0 - y),
    nn.ReLU: lambda y: (y > 0).to(y.dtype),
}


def input_gradient(net: nn.Sequential, x: torch.Tensor) -> torch.Tensor:
    """``d sum(net(x)) / d x``, written as arithmetic instead of through the autograd engine.

    A Hamiltonian or symplectic model differentiates its own network inside ``forward``, and ``torch.jit.trace``
    cannot record that: the tracer runs the backward pass in a context it does not trace, and refuses the constants
    it finds there. Writing the same chain rule out layer by layer gives ordinary ops — which trace, script and, since
    every factor is built from the layer's own parameters, still differentiate for training and for a second
    derivative. ``tests/test_export_of_differentiating_models.py`` holds it against ``torch.autograd.grad``.

    ``net`` is an ``nn.Sequential`` of ``nn.Linear`` and the activations in :data:`_ACTIVATION_DERIVATIVE`, the shape
    the two models build for their Hamiltonian. The output must be one value per sample (a Hamiltonian is a scalar);
    with more, this is the gradient of the sum, not the Jacobian. Anything else in the sequence is refused by name
    rather than quietly skipped, because a derivative taken through an unknown layer is a wrong number, not a gap.
    """
    layers = list(net.children())
    if not layers:
        raise TypeError("input_gradient needs a network with at least one layer; got an empty one")
    values = [x]
    for layer in layers:
        values.append(layer(values[-1]))
    grad = torch.ones_like(values[-1])
    for index in range(len(layers) - 1, -1, -1):
        layer = layers[index]
        if isinstance(layer, nn.Linear):
            grad = grad @ layer.weight
            continue
        derivative = _ACTIVATION_DERIVATIVE.get(type(layer))
        if derivative is None:
            supported = ", ".join(["nn.Linear"] + [activation.__name__ for activation in _ACTIVATION_DERIVATIVE])
            raise TypeError(
                f"input_gradient differentiates {supported}; {type(layer).__name__} at position {index} is not one "
                "of them, and a derivative taken through a layer with no rule here would be a wrong number."
            )
        grad = grad * derivative(values[index + 1])
    return grad


@dataclass
class ContOutput:
    """
    Standard output for continuous-time / probabilistic dynamics models.

    y:
      - forecasts: (B, H, out_dim) OR trajectories (B, T, out_dim)
    dist (optional):
      - if probabilistic, store params in extras["dist"]
    """
    y: torch.Tensor
    losses: dict[str, torch.Tensor]
    extras: dict[str, Any]


class ContinuousModelBase(nn.Module):
    def __init__(self):
        super().__init__()

    @staticmethod
    def mse(y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.mean((y_hat - y) ** 2)

    @staticmethod
    def gaussian_nll(mu: torch.Tensor, logvar: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # diagonal Gaussian negative log-likelihood
        return 0.5 * torch.mean(logvar + (y - mu) ** 2 * torch.exp(-logvar))
