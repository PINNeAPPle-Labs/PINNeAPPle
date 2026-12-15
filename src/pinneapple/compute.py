"""``pp.compute``: which backend a calculation runs on, chosen explicitly and never silently.

Two questions live here, and they are different ones:

* **which array engine** -- ``pinneapple_tools.compute_backends`` provides PyTorch, JAX and Warp behind one
  interface, with ``get_backend``/``set_backend``. A backend that is not installed is *declared*, not downgraded:
  a calculation that asked for JAX and got NumPy is a different calculation.
* **which machine** -- ``pinneapple_tools.remote`` provides the targets a job can run on (this interpreter, this
  machine's shell, a host across ssh), each with a measured availability and a wall-clock limit that is enforced
  where it can be. :meth:`Compute.select` refuses an unavailable target and says what it measured.

The two are not interchangeable: choosing the ssh target says nothing about the array engine inside the job.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # the names are resolved lazily below; this is what they are
    from pinneapple_tools.compute_backends import Backend, JAXBackend, get_backend, set_backend
    from pinneapple_tools.remote import (
        KINDS,
        BackendUnavailable,
        Compute,
        JobRefused,
        Limits,
        RemoteError,
        Target,
        probe_all,
        worker_report,
    )
__all__ = [
    "get_backend",
    "set_backend",
    "Backend",
    "JAXBackend",
    "Compute",
    "Target",
    "Limits",
    "probe_all",
    "worker_report",
    "KINDS",
    "RemoteError",
    "BackendUnavailable",
    "JobRefused",
]

_EXPORTS = {
    "get_backend": ("pinneapple_tools.compute_backends", "get_backend"),
    "set_backend": ("pinneapple_tools.compute_backends", "set_backend"),
    "Backend": ("pinneapple_tools.compute_backends", "Backend"),
    "JAXBackend": ("pinneapple_tools.compute_backends", "JAXBackend"),
    "Compute": ("pinneapple_tools.remote", "Compute"),
    "Target": ("pinneapple_tools.remote", "Target"),
    "Limits": ("pinneapple_tools.remote", "Limits"),
    "probe_all": ("pinneapple_tools.remote", "probe_all"),
    "worker_report": ("pinneapple_tools.remote", "worker_report"),
    "KINDS": ("pinneapple_tools.remote", "KINDS"),
    "RemoteError": ("pinneapple_tools.remote", "RemoteError"),
    "BackendUnavailable": ("pinneapple_tools.remote", "BackendUnavailable"),
    "JobRefused": ("pinneapple_tools.remote", "JobRefused"),
}


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attribute = _EXPORTS[name]
        value = getattr(importlib.import_module(module_name), attribute)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'pinneapple.compute' has no attribute '{name}'")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
