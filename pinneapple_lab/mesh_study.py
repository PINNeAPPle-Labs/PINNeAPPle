"""Mesh studies inside a lab experiment: the grid convergence index recorded on the run's trust card.

The computation lives in :mod:`pinneapple_analysis.verification.mesh_family` (three systematically refined solves,
Roache's index, Celik's observed order). This module is the lab side of it: it runs the family through an
experiment's own solver and records each quantity's band as ``<label>_<quantity>_gci`` plus a
``kind="uncertainty"`` check, which is what the trust card's uncertainty stage reads.

    from pinneapple_lab.mesh_study import mesh_study
    mesh_study(ctx, "tip_deflection", run=lambda n: {"tip_deflection": solve_with(n)},
               resolutions=(6, 12, 24), order=2.0)

``run(n)`` is the only hook: it takes a resolution and returns ``{quantity: value}``, so OpenFOAM, CalculiX, the LBM
lattice or the FE solver plug in without this module changing.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence

from pinneapple_analysis.verification.mesh_family import MeshFamily, mesh_family

from .uq import gci_check

__all__ = ["MeshFamily", "mesh_family", "mesh_study"]


def mesh_study(
    ctx,
    label: str,
    run: Callable[[float], Mapping[str, float]],
    resolutions: Sequence[int] = (6, 12, 24),
    quantities: Iterable[str] | None = None,
    *,
    order: float | None = None,
    max_band: float = 0.05,
    h_of: Callable[[float], float] | None = None,
    inputs: Mapping[str, float] | None = None,
) -> dict[str, dict]:
    """Run a mesh family inside a lab experiment and record its bands and checks on ``ctx``.

    Each quantity gets ``<label>_<quantity>_gci`` as a metric and a ``kind="uncertainty"`` check through
    :func:`pinneapple_lab.uq.gci_check`. The resolutions, the values and the Richardson-extrapolated value are
    recorded as an input, so the run can be reproduced without the script that produced it.
    """
    family = mesh_family(run, resolutions, quantities, order=order, h_of=h_of)
    if inputs is not None:
        ctx.input(label, dict(inputs))
    for name, q in family.quantities.items():
        gci_check(ctx, f"{label}_{name}", q["values"], list(family.spacing), order=order, max_band=max_band)
        ctx.input(f"{label}_{name}_meshes", {"resolutions": list(family.resolutions),
                                             "spacing": list(family.spacing),
                                             "values": q["values"],
                                             "extrapolated": q["extrapolated"],
                                             "observed_order": q["order"]})
    return family.quantities
