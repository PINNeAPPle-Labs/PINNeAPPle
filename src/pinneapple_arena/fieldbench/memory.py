"""How much memory a trial actually used, measured rather than inferred from the parameter count.

A leaderboard that ranks accuracy alone answers half the question. Two models with the same error and a
tenfold difference in memory are not the same choice, and the difference is invisible until the run that
does not fit. Three numbers go beside the accuracy:

``bytes_parameters``
    the weights, from ``sum(p.numel()) * 4``.
``bytes_training``
    the four copies a training step holds — weights, gradients and the two Adam moments.
``rss_delta_bytes``
    the change in the process's resident set across the trial, which is the *measured* number and the only one
    that includes activations and the allocator's own overhead.

The third is a measurement with a known weakness and it is reported with it rather than replaced by a guess:
the allocator does not return memory to the operating system, so a trial that runs after a larger one can show
a delta near zero. That makes it a lower bound on the peak, not an estimate of it, and the field is named
``rss_delta`` rather than ``peak_memory`` so nobody reads it as the latter.

    >>> from pinneapple_arena.fieldbench.memory import footprint
    >>> import torch
    >>> footprint(torch.nn.Linear(10, 10))["bytes_parameters"]
    440
"""
from __future__ import annotations

import os
import sys
from typing import Any

try:
    import resource
except ImportError:  # Windows has no resource module; see _windows_working_set
    resource = None

#: Bytes per floating-point number in the default dtype.
BYTES = 4

#: The copies of the weights a training step holds: the weights, their gradients, and two Adam moments.
TRAINING_COPIES = 4


def _windows_working_set() -> tuple[int, int] | None:
    """The current and the peak working set of this process in bytes, ``None`` if the Windows call fails."""
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):  # PROCESS_MEMORY_COUNTERS
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    *((name, ctypes.c_size_t) for name in (
                        "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                        "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage",
                        "PeakPagefileUsage"))]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    query = kernel32.K32GetProcessMemoryInfo
    query.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    query.restype = wintypes.BOOL
    counters = Counters(cb=ctypes.sizeof(Counters))
    if not query(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return None
    return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)


def rss_bytes() -> int:
    """The process's current resident set, in bytes, on the three platforms this runs on.

    0 means that it could not be read. It is not a measurement: use :func:`rss_delta_bytes` for a difference.
    """
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except Exception:  # noqa: BLE001 - psutil is optional; the platform readers below are enough
        pass
    if sys.platform == "win32":
        working_set = _windows_working_set()
        return working_set[0] if working_set else 0
    if sys.platform == "darwin":
        import subprocess

        out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())],
                             capture_output=True, text=True, check=False)
        try:
            return int(out.stdout.strip()) * 1024
        except ValueError:
            return 0
    try:
        with open("/proc/self/statm", encoding="ascii") as handle:
            pages = int(handle.read().split()[1])
        return pages * resource.getpagesize()
    except (OSError, ValueError, IndexError):
        return 0


def rss_delta_bytes(started: int) -> int | None:
    """The change of the resident set since the reading ``started``, ``None`` if either reading failed."""
    now = rss_bytes()
    return now - started if started and now else None


def peak_rss_bytes() -> int:
    """The process's peak resident set since it started.

    ``ru_maxrss`` is bytes on macOS and kilobytes on Linux, which is the trap this function exists to close.
    Windows has no ``ru_maxrss``; its peak working set is the same quantity. 0 means that it could
    not be read, not a measurement.
    """
    if sys.platform == "win32":
        working_set = _windows_working_set()
        return working_set[1] if working_set else 0
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if sys.platform == "darwin" else value * 1024


def footprint(model: Any) -> dict[str, int]:
    """The weights and the training footprint of a model, from its parameter count."""
    import torch

    total = 0
    for parameter in model.parameters():
        if isinstance(parameter, torch.nn.parameter.UninitializedParameter):
            continue
        total += int(parameter.numel())
    return {
        "bytes_parameters": total * BYTES,
        "bytes_training": total * BYTES * TRAINING_COPIES,
    }


class Trial:
    """A context manager that reports the resident-set change over the block it wraps.

    ``delta`` is ``None`` when the resident set could not be read.

    >>> import torch
    >>> with Trial() as trial:                    # doctest: +SKIP
    ...     model = torch.nn.Linear(1000, 1000)
    >>> trial.delta >= 0                          # doctest: +SKIP
    True
    """

    def __init__(self) -> None:
        self.started = 0
        self.delta: int | None = None

    def __enter__(self) -> Trial:
        self.started = rss_bytes()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.delta = rss_delta_bytes(self.started)
