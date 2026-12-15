"""Mesh-family studies: the grid convergence index of a quantity, computed from the case's own solver.

A result is only a number once it is known how much of it is the mesh. This module runs one case across a family of
systematically refined meshes, reads the quantity of interest at each level, and reports Roache's grid convergence
index and the observed order of accuracy, recording both as a metric and an ``kind="uncertainty"`` check, so the
trust card's uncertainty stage can read *answered* from the run itself.

    from pinneapple_lab.mesh_study import mesh_study
    mesh_study(ctx, "tip_deflection", run=lambda n: {"tip_deflection": solve_with(n) / 1e3},
               resolutions=(6, 12, 24), quantities=("tip_deflection",), order=2.0)

``run(n)`` is the only hook: it takes an element count (or any resolution knob the caller's solver understands) and
returns ``{quantity: value}``. Anything else -- OpenFOAM, CalculiX, an LBM lattice, the FE solver -- plugs in without
this module changing, which is the same contract :func:`pinneapple_lab.uq.gci_check` already uses.

What it refuses, and why refusing matters: fewer than three resolutions (two give a difference, not an order), a
non-constant refinement ratio (the order formula assumes a systematic refinement, and a varying ratio biases it), and
a quantity whose value does not change at all (no error, so no order: the case is not sensitive to the mesh and the
band would be a decoration rather than a measurement).
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from .convergence import richardson_extrapolate

__all__ = ["MeshFamily", "mesh_family"]


@dataclass
class MeshFamily:
    """The result of one mesh family: per quantity, the values, the spacings and the convergence indices."""
    resolutions: tuple[float, ...]
    spacing: tuple[float, ...]
    quantities: dict[str, dict] = field(default_factory=dict)
    order: float | None = None

    def band(self, quantity: str) -> float:
        """The GCI band (relative) of one quantity, as a fraction of the fine-mesh value."""
        return float(self.quantities[quantity]["gci"])

    def table(self) -> list[dict]:
        """One row per quantity, in the shape a report prints."""
        return [{"quantity": name, "values": q["values"], "gci": q["gci"], "order": q["order"],
                 "extrapolated": q["extrapolated"]}
                for name, q in self.quantities.items()]


def _check_resolutions(resolutions: Sequence[float]) -> tuple[float, ...]:
    """The resolution knob is a number, not necessarily a count: a ``cells_per_length`` ladder or a cell size both
    pass through here, and only their ratios matter."""
    resolutions = tuple(float(r) for r in resolutions)
    if len(resolutions) < 3:
        raise ValueError(f"a mesh family needs at least three meshes (got {len(resolutions)}): two give a "
                         f"difference, not an observed order")
    if len(set(resolutions)) != len(resolutions):
        raise ValueError(f"the resolutions repeat a value (got {resolutions})")
    return resolutions


def mesh_family(
    run: Callable[[float], Mapping[str, float]],
    resolutions: Sequence[float] = (6, 12, 24),
    quantities: Iterable[str] | None = None,
    *,
    order: float | None = None,
    h_of: Callable[[float], float] | None = None,
) -> MeshFamily:
    """Run ``run`` on each resolution and compute the convergence index of every quantity.

    Parameters
    ----------
    run : ``run(n)`` -> mapping of quantity name to value, for the mesh with ``n`` elements per characteristic
        direction (or whatever the caller's resolution knob means).
    resolutions : ascending element counts with a constant ratio, coarse first. Three is the minimum that yields an
        observed order; a fourth lets the order be checked on two intervals.
    quantities : the quantities to follow. ``None`` takes every key the first run returns.
    order : the formal order of the scheme, used for the extrapolation. ``None`` lets the Celik fixed-point find the
        observed order, which is what a study with three or more levels should do.
    h_of : ``h_of(n)`` -> representative cell size. Defaults to ``1/n``: with a constant ratio in ``n`` that is also
        a constant ratio in ``h``, and the two agree up to the factor that cancels in the order formula.

    Raises
    ------
    ValueError
        on fewer than three resolutions, a non-ascending sequence, a quantity missing from a level, a non-finite
        value, or a quantity that is identical at every level (nothing to measure).
    """
    resolutions = _check_resolutions(resolutions)
    h = [float(h_of(n)) if h_of else 1.0 / float(n) for n in resolutions]
    # The invariant a convergence study needs is on the *spacings*, not on the knob: they must fall strictly, in the
    # order the runs are given (coarse first), at a constant ratio. A solver that exposes a cell size passes the
    # sizes themselves and h_of=lambda h: h.
    if any(b >= a for a, b in zip(h, h[1:], strict=False)):
        raise ValueError(f"the meshes must refine from coarse to fine: the spacings {h} do not decrease")
    ratios = [a / b for a, b in zip(h, h[1:], strict=False)]
    if max(ratios) - min(ratios) > 5e-2 * max(ratios):
        raise ValueError(f"the spacings {h} do not refine at a constant ratio ({[f'{r:.4f}' for r in ratios]}); the "
                         f"order estimate assumes a systematic refinement")

    levels: list[Mapping[str, float]] = []
    for n in resolutions:
        values = run(n)
        if not isinstance(values, Mapping):
            raise TypeError(f"run({n}) returned {type(values).__name__}; a mesh family run returns "
                            f"a mapping of quantity name to value")
        levels.append(values)
    names = tuple(quantities) if quantities is not None else tuple(levels[0])
    if not names:
        raise ValueError("the first run returned no quantities to follow")

    out: dict[str, dict] = {}
    for name in names:
        try:
            series = [float(level[name]) for level in levels]
        except KeyError as exc:
            raise ValueError(f"quantity {name!r} is missing from the run at some resolution") from exc
        if not all(math.isfinite(v) for v in series):
            raise ValueError(f"quantity {name!r} is not finite at every resolution ({series})")
        if max(series) - min(series) == 0.0:
            raise ValueError(f"quantity {name!r} is identical at every resolution ({series[0]:g}): the case does "
                             f"not depend on the mesh, so its band would be decoration rather than a measurement")
        # Roache/Celik live in .convergence; this is the same computation over the three finest meshes, which is
        # what the observed-order fixed point needs.
        coarse, medium, fine = series[-3], series[-2], series[-1]
        r = h[-2] / h[-1]          # successive refinement (r21); the total coarse-to-fine ratio is r squared
        conv = richardson_extrapolate(coarse, medium, fine, r, p_assumed=order)
        out[name] = {"values": series, "gci": float(conv.gci_fine), "order": float(conv.observed_order),
                     "extrapolated": float(np.asarray(conv.extrapolated_value).ravel()[0]),
                     "refinement_ratio": float(r)}
    return MeshFamily(resolutions=resolutions, spacing=tuple(h), quantities=out, order=order)
