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
import resource
import sys
from typing import Any

#: Bytes per floating-point number in the default dtype.
BYTES = 4

#: The copies of the weights a training step holds: the weights, their gradients, and two Adam moments.
TRAINING_COPIES = 4


def rss_bytes() -> int:
    """The process's current resident set, in bytes, on the three platforms this runs on."""
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except Exception:  # noqa: BLE001 - psutil is optional; the platform readers below are enough
        pass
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


def peak_rss_bytes() -> int:
    """The process's peak resident set since it started.

    ``ru_maxrss`` is bytes on macOS and kilobytes on Linux, which is the trap this function exists to close.
    """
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

    >>> import torch
    >>> with Trial() as trial:                    # doctest: +SKIP
    ...     model = torch.nn.Linear(1000, 1000)
    >>> trial.delta >= 0                          # doctest: +SKIP
    True
    """

    def __init__(self) -> None:
        self.started = 0
        self.delta = 0

    def __enter__(self) -> Trial:
        self.started = rss_bytes()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.delta = rss_bytes() - self.started
