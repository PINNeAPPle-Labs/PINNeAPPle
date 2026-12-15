"""``pp.training``: the loop that fits a model, and the policy that decides how.

``pinneapple_neural.trainer`` holds ``Trainer``, its configuration and the specialised trainers
(time-marching, causal, distributed). ``pp.train`` is the older alias for the same package; this
namespace names the *act* rather than the package, which is what a user is looking for when they ask
how to train something.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # the names are resolved lazily below; this is what they are
    from pinneapple_neural.trainer import TrainConfig, Trainer
__all__ = ["Trainer", "TrainConfig"]

_EXPORTS = {
    "Trainer": ("pinneapple_neural.trainer", "Trainer"),
    "TrainConfig": ("pinneapple_neural.trainer", "TrainConfig"),
}


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attribute = _EXPORTS[name]
        value = getattr(importlib.import_module(module_name), attribute)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'pinneapple.training' has no attribute '{name}'")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
