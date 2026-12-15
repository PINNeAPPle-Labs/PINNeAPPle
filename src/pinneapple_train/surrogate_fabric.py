"""``pinneapple_train.surrogate_fabric`` compatibility submodule -- the code lives in
``pinneapple_neural.trainer.surrogate_fabric``.

The issue that asked for this module (#944) named it on ``pinneapple_train``, which is the shim
package every earlier training import went through; the implementation sits next to the trainers, as
this package's own docstring asks for new code.
"""
from pinneapple_neural.trainer.surrogate_fabric import (
    Candidate,
    ConformalInterval,
    FabricBundle,
    Selection,
    TargetMetrics,
    ValidityEnvelope,
    default_candidates,
    fit,
    register_family,
)

__all__ = [
    "Candidate",
    "ConformalInterval",
    "FabricBundle",
    "Selection",
    "TargetMetrics",
    "ValidityEnvelope",
    "default_candidates",
    "fit",
    "register_family",
]
