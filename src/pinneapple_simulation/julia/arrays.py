"""Arrays across the bridge: one canonical layout, and no copy when the array is already in it.

A C-contiguous ``float64`` NumPy array crosses into a Julia function as a ``PythonCall.PyArray`` **view**: Julia
reads and writes the NumPy buffer in place, which is what makes the Python right-hand side of
:func:`pinneapple_simulation.julia.ode.integrate_python` cost one conversion per step rather than three (verified by
``tests/test_julia_bridge.py``: a Julia function that writes into the vector it was given is seen in NumPy). Anything
else -- a list, an integer array, a non-contiguous slice, a Fortran-ordered matrix -- is converted once, here, to the
layout that crosses without a copy.

The same helpers answer for a back-end that never sees Julia (the fake backend in the tests, or a NumPy-only path):
:func:`to_julia` returns the canonical array itself, so ``to_julia(x) is x`` holds for an array that is already
canonical, and :func:`to_numpy` gives the same array back. That is the round trip the tests check without Julia.
"""
from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["canonical", "is_canonical", "to_julia", "to_numpy", "state_matrix"]


def is_canonical(values: Any) -> bool:
    """True when ``values`` is a C-contiguous float64 ``ndarray`` -- the layout that crosses without a copy."""
    return isinstance(values, np.ndarray) and values.dtype == np.float64 and values.flags["C_CONTIGUOUS"]


def canonical(values: Any) -> np.ndarray:
    """``values`` as a C-contiguous float64 array; the same object when it already is one (no copy)."""
    if is_canonical(values):
        return values
    return np.ascontiguousarray(np.asarray(values, dtype=np.float64))


def to_julia(values: Any) -> np.ndarray:
    """What a Julia function receives for ``values``: the canonical array, read in place by PythonCall.

    No copy happens for an array :func:`is_canonical` accepts; every other input is converted once here instead of
    once per call. Julia sees a ``PyArray`` view, so a solve that fills an output buffer in Julia writes straight
    into this memory.
    """
    return canonical(values)


def to_numpy(values: Any) -> np.ndarray:
    """A Julia array (a NumPy array, a nested list, anything array-like) as the canonical NumPy array.

    ``values`` itself when it is already canonical, so the Python side never copies a trajectory it just received.
    """
    if is_canonical(values):
        return values
    if not isinstance(values, (list, tuple, np.ndarray)) and not hasattr(values, "__array__"):
        values = list(values)                                     # a Julia vector: iterate once
    return canonical(values)


def state_matrix(values: Any, n_states: int | None = None) -> np.ndarray:
    """A trajectory as ``(n_states, n_times)``, the shape every ``integrate`` backend returns.

    A one-dimensional input is taken as a single state over time and returned as ``(1, n)``; a matrix keeps its
    orientation, and a transposed one (``n_times`` rows) is recognised when ``n_states`` is given.
    """
    array = to_numpy(values)
    if array.ndim == 1:
        return array.reshape(1, -1)
    if array.ndim != 2:
        raise ValueError(f"a trajectory must be one- or two-dimensional, got shape {array.shape}")
    if n_states is not None and array.shape[0] != n_states and array.shape[1] == n_states:
        return array.T
    return array
