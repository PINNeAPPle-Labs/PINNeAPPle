"""The adapters: one thin subclass per backend, each with only what the backend actually adds."""
from .sklearn_adapter import SklearnEstimator
from .torch_adapter import TorchEstimator

__all__ = ["SklearnEstimator", "TorchEstimator"]
