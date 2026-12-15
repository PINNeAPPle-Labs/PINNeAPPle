# Canonical model — preferred over NeuralNetwork/PINN for new code.
from pinneapple_neural.architectures.pinns.vanilla import VanillaPINN  # noqa: F401

from .autodiff import DerivativeComputer, ensure_requires_grad
from .pinn_factory import PINN, NeuralNetwork, PINNFactory, PINNProblemSpec
from .signals import TabulatedSignal
from .sympy_backend import CompiledEquation, SympyTorchCompiler

__all__ = [
    # Backwards-compatible factory models
    "NeuralNetwork",
    "PINN",
    # Canonical PINN model (preferred)
    "VanillaPINN",
    "PINNFactory",
    "PINNProblemSpec",
    "SympyTorchCompiler",
    "CompiledEquation",
    "DerivativeComputer",
    "ensure_requires_grad",
    "TabulatedSignal",
]
