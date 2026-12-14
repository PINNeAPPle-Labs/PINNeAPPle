"""Moving a field between two interfaces that do not share a mesh, without losing what it carries.

Two solvers coupled at an interface almost never discretise that interface the same way: the fluid's surface mesh has
one set of faces, the solid's has another, and neither is a refinement of the other. Interpolating point values is the
easy thing to do and it is wrong for anything conserved — the flux that leaves one side does not arrive at the other,
and a coupled run then converges to a solution that quietly creates or destroys heat, mass or force at the seam.

The transfer here is by **overlap**, not by interpolation: a target cell's value is the length- (or area-) weighted
average of the source cells it covers, so the integral of the field is preserved exactly and a constant field arrives
as the same constant, whatever the two discretisations are. That is the property a coupling needs, and it is the one
:func:`check` measures rather than asserts.

The method is first-order accurate for a smooth field, which is the honest price of conservation: a linear
reconstruction would be second-order and would not conserve on a non-matching interface without a mortar space. For a
coupled run, conservation is the property that matters and the accuracy is what the mesh buys.

    from pinneapple_simulation.multiphysics.transfer import check, transfer_1d

    coarse = np.linspace(0.0, 1.0, 5)          # four cells
    fine = np.linspace(0.0, 1.0, 9)            # eight, not a refinement of the four
    moved = transfer_1d(coarse, fine, np.array([1.0, 2.0, 3.0, 4.0]))
    check(coarse, fine, np.array([1.0, 2.0, 3.0, 4.0]))["conservation_error"]
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

#: What :func:`check` reports. ``conservation_error`` and ``constant_error`` are the two that must be at round-off;
#: ``linear_l1`` is the accuracy and is expected to be first order, so it is reported and not asserted.
MEASURES = ("conservation_error", "constant_error", "linear_l1", "uncovered")

#: Below this the two discretisations are the same interface and there is nothing to transfer.
TOL = 1e-14


@dataclass(frozen=True)
class Transfer:
    """One transfer, with what it moved and what it could not cover."""

    values: np.ndarray
    source_measure: float
    target_measure: float
    covered: float

    @property
    def uncovered(self) -> float:
        """The measure of the target the source does not reach. A field there is zero because nothing said otherwise."""
        return max(self.target_measure - self.covered, 0.0)

    def describe(self) -> dict[str, Any]:
        return {"cells": int(self.values.size), "source_measure": self.source_measure,
                "target_measure": self.target_measure, "covered": self.covered, "uncovered": self.uncovered}


def _edges(edges: Any, what: str) -> np.ndarray:
    array = np.asarray(edges, dtype=float).ravel()
    if array.size < 2:
        raise ValueError(f"{what} needs at least two edges to describe one cell, got {array.size}")
    if not np.all(np.diff(array) > 0):
        raise ValueError(f"{what} edges must be strictly increasing; got {array.tolist()[:6]}...")
    return array


def transfer_1d(source_edges: Any, target_edges: Any, values: Any) -> Transfer:
    """Move a cell-centred field from one 1-D discretisation to another by overlap, conserving its integral.

    ``source_edges`` and ``target_edges`` are the cell boundaries (``n + 1`` for ``n`` cells) and may be any two
    increasing sequences: neither has to be a refinement of the other, and they do not have to span the same interval.
    A target cell the source does not reach is zero, and :attr:`Transfer.uncovered` says how much of the target that
    was -- a coupling that silently fills a gap with zero is the failure this reports instead.
    """
    src = _edges(source_edges, "source")
    dst = _edges(target_edges, "target")
    field = np.asarray(values, dtype=float).ravel()
    if field.size != src.size - 1:
        raise ValueError(f"{field.size} values for {src.size - 1} source cells")
    if not np.all(np.isfinite(field)):
        raise ValueError("the field carries a non-finite value; a transfer would spread it over the interface")

    out = np.zeros(dst.size - 1, dtype=float)
    covered = 0.0
    j = 0
    for i in range(dst.size - 1):
        lo, hi = dst[i], dst[i + 1]
        width = hi - lo
        if width <= 0:
            continue
        # the source cells that can touch [lo, hi]; the pointer only moves forward because both are sorted
        while j < src.size - 1 and src[j + 1] <= lo:
            j += 1
        k = j
        total = 0.0
        while k < src.size - 1 and src[k] < hi:
            overlap = min(hi, src[k + 1]) - max(lo, src[k])
            if overlap > 0:
                total += overlap * field[k]
                covered += overlap
            k += 1
        out[i] = total / width
    return Transfer(values=out, source_measure=float(src[-1] - src[0]), target_measure=float(dst[-1] - dst[0]),
                    covered=float(covered))


def transfer_2d(source_x: Any, source_y: Any, target_x: Any, target_y: Any, values: Any) -> Transfer:
    """The same overlap transfer on a structured interface, as the tensor product of the two 1-D transfers.

    ``values`` is indexed ``[iy, ix]`` on the source grid. The product of two conservative 1-D transfers conserves the
    area integral, which is what a surface flux needs; it is not a general polygonal mortar, and a genuinely
    unstructured interface is out of scope here rather than approximated.
    """
    field = np.asarray(values, dtype=float)
    sx, sy = _edges(source_x, "source x"), _edges(source_y, "source y")
    if field.shape != (sy.size - 1, sx.size - 1):
        raise ValueError(f"values has shape {field.shape}, the source grid is {(sy.size - 1, sx.size - 1)}")
    along_x = np.stack([transfer_1d(sx, target_x, row).values for row in field], axis=0)
    along_y = np.stack([transfer_1d(sy, target_y, along_x[:, i]).values for i in range(along_x.shape[1])], axis=1)
    tx, ty = _edges(target_x, "target x"), _edges(target_y, "target y")
    return Transfer(values=along_y,
                    source_measure=float((sx[-1] - sx[0]) * (sy[-1] - sy[0])),
                    target_measure=float((tx[-1] - tx[0]) * (ty[-1] - ty[0])),
                    covered=float(max(tx[-1] - tx[0], 0.0) * max(ty[-1] - ty[0], 0.0)))


def _integral(edges: np.ndarray, values: np.ndarray) -> float:
    return float(np.sum(np.diff(edges) * values))


def check(source_edges: Any, target_edges: Any, values: Any) -> dict[str, Any]:
    """Measure the transfer instead of trusting it: conservation, constant preservation, accuracy and coverage.

    The three numbers answer three different questions and only two of them are pass/fail. ``conservation_error`` is
    the relative difference between the integral before and after, over the span both discretisations share, and it
    must be at round-off. ``constant_error`` is how far a constant field moves, and it must be zero. ``linear_l1`` is
    the accuracy against an exact linear field, and it is first order by construction -- reported so a caller can see
    what the conservation cost, not asserted.
    """
    src, dst = _edges(source_edges, "source"), _edges(target_edges, "target")
    field = np.asarray(values, dtype=float).ravel()
    moved = transfer_1d(src, dst, field)

    lo = max(src[0], dst[0])
    hi = min(src[-1], dst[-1])
    if hi <= lo:
        raise ValueError("the two interfaces do not overlap, so there is nothing to transfer between them")
    before = _integral_over(src, field, lo, hi)
    after = _integral_over(dst, moved.values, lo, hi)
    scale = max(abs(before), TOL)
    conservation = abs(after - before) / scale

    constant = transfer_1d(src, dst, np.full(field.size, 3.25)).values
    constant_error = float(np.max(np.abs(constant - 3.25)))

    # accuracy: move the coordinate itself and compare with the target's own cell centres, over the shared span
    linear = transfer_1d(src, dst, 0.5 * (src[:-1] + src[1:])).values
    centres = 0.5 * (dst[:-1] + dst[1:])
    inside = (centres >= lo) & (centres <= hi)
    linear_l1 = float(np.mean(np.abs(linear[inside] - centres[inside]))) if inside.any() else 0.0

    return {"conservation_error": float(conservation), "constant_error": constant_error,
            "linear_l1": linear_l1, "uncovered": moved.uncovered,
            "integral_before": before, "integral_after": after,
            "source_cells": int(field.size), "target_cells": int(dst.size - 1),
            "measures": list(MEASURES)}


def _integral_over(edges: np.ndarray, values: np.ndarray, lo: float, hi: float) -> float:
    """The integral of a cell-centred field over ``[lo, hi]``, clipped to the cells that actually cover it."""
    total = 0.0
    for i in range(edges.size - 1):
        overlap = min(hi, edges[i + 1]) - max(lo, edges[i])
        if overlap > 0:
            total += overlap * values[i]
    return float(total)


def _linear_over(edges: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """The cell average of ``x`` over each target cell, which is what a first-order transfer of ``x`` should give."""
    centres = 0.5 * (edges[:-1] + edges[1:])
    inside = (centres >= lo) & (centres <= hi)
    return centres[inside]
