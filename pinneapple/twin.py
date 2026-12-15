"""``pp.twin``: a digital twin -- state, sensors, prediction and the anomaly it raises.

The runtime is ``pinneapple_systems.digital_twin``: a twin holds its state, is updated by measurements
and can say when what it sees stops matching what it expects. This module is the door onto it, and the
same objects -- a second ``DigitalTwin`` with the same name would be a second answer to "what is the
state now".

A twin here needs no CAD and no neural network: the pipe-loop twin in
``pinneapple_systems.digital_twin.pipe_loop`` is a process model with a Kalman filter, and it is the
case the library tests. What a twin *does* need is a state it can update and a check it can fail.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # the names are resolved lazily below; this is what they are
    from pinneapple_systems.digital_twin import Alert, AnomalyMonitor, DigitalTwin
    from pinneapple_systems.digital_twin.api import Twin
__all__ = ["DigitalTwin", "AnomalyMonitor", "Alert", "Twin"]

_EXPORTS = {
    "DigitalTwin": ("pinneapple_systems.digital_twin", "DigitalTwin"),
    "AnomalyMonitor": ("pinneapple_systems.digital_twin", "AnomalyMonitor"),
    "Alert": ("pinneapple_systems.digital_twin", "Alert"),
    "Twin": ("pinneapple_systems.digital_twin.api", "Twin"),
}


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attribute = _EXPORTS[name]
        value = getattr(importlib.import_module(module_name), attribute)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'pinneapple.twin' has no attribute '{name}'")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
