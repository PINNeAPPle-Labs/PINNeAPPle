from __future__ import annotations

"""Model adapters.

Adapters provide a uniform way to call models given a dict-batch, without
requiring every existing model implementation to be refactored at once.

The Arena can select an adapter automatically from a ModelSpec.
"""

from .ae import AutoEncoderAdapter
from .base import ModelAdapter, select_adapter
from .gnn import GNNAdapter
from .operators import OperatorAdapter
from .pinn import PINNAdapter
from .ts import TimeSeriesAdapter

__all__ = [
    "ModelAdapter",
    "select_adapter",
    "PINNAdapter",
    "OperatorAdapter",
    "GNNAdapter",
    "TimeSeriesAdapter",
    "AutoEncoderAdapter",
]
