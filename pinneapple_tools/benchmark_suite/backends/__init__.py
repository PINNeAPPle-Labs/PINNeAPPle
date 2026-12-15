from __future__ import annotations

from .base import Backend
from .deepxde_backend import DeepXDEBackend
from .jax_pinn import JAXPINNBackend
from .native_pinn import NativePINNBackend
from .physicsnemo_sym import PhysicsNeMoSymBackend
from .pinneapple_models_backend import PinneappleModelsBackend

__all__ = [
    "Backend",
    "NativePINNBackend",
    "PinneappleModelsBackend",
    "PhysicsNeMoSymBackend",
    "DeepXDEBackend",
    "JAXPINNBackend",
]