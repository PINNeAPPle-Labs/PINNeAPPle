"""Mesh independence: is the number being reported a property of the physics, or of the mesh it was computed on?

A quality gate answers "is this mesh free of defects". This module answers the other half of the question: "does the
answer stop changing when the mesh gets finer, and how much of it is left to doubt at the size the case will run at".
Three meshes are the minimum (Roache 1994; Celik et al. 2008), and the calculation itself is not repeated here — it is
:func:`pinneapple_analysis.validation.mesh_adequacy.indice_convergencia`, the one the refinement study was written to
feed. What this module adds is the two things that make it a decision:

* **the hierarchy** — which mesh each value came from, its representative cell size and the refinement ratio between
  consecutive meshes, derived from the levels when they are given by size and from the cell counts otherwise. The
  ratios that :func:`pinneapple_simulation.meshing.estudo_de_refino` returns go straight in;
* **the tolerance** — :func:`mesh_independence` says whether the fine-mesh GCI is inside *the tolerance of this
  quantity* (5 % is a convention, not a rule), classifies what kind of non-answer the family gave (oscillatory, not
  yet asymptotic, converged), and names the coarsest mesh that still meets the tolerance.

    from pinneapple_simulation.meshing import mesh_independence

    study = mesh_independence([
        {"name": "coarse", "cells": 8_000,  "value": 7.62},
        {"name": "medium", "cells": 64_000, "value": 7.20},
        {"name": "fine",   "cells": 512_000, "value": 7.05},
    ], tolerance=0.02)
    study["gci"], study["p"], study["adequate"], study["recommended"]

An error of 20 % that halves at every refinement is a converged study; an error of 2 % that wanders between
refinements is not, and the classification says which one it saw rather than averaging the two into a number.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = ["CLASSIFICATIONS", "mesh_independence"]

#: What the family of meshes did, one word each, with what it means for the number being reported.
CLASSIFICATIONS = {
    "converged": "the quantity is stable under refinement: the fine-mesh GCI is inside the tolerance",
    "not_converged": "the family is converging monotonically but the fine mesh is still outside the tolerance: "
                     "refine once more, or report the number with its GCI next to it",
    "oscillatory": "the values go up and down with refinement: the GCI formula does not apply, and neither does the "
                   "fine-mesh value as a converged answer",
    "no_asymptotic_range": "the observed order is not positive: the family is not refining into the asymptotic range, "
                           "so the extrapolated value means nothing",
    "indistinguishable": "the two finest meshes give the same number to within rounding: there is nothing left to "
                         "converge",
}


def mesh_independence(levels: Sequence[Mapping[str, Any]], *, tolerance: float = 0.05, quantity: str = "value",
                      sizes: Sequence[float] | None = None, razoes: Sequence[float] | None = None) -> dict[str, Any]:
    """Classify a family of meshes and say whether it is adequate for ``tolerance``.

    ``levels`` is a sequence of ``{"name", "cells" | "h", "value"}`` in any order; ``value`` is the quantity the
    decision depends on (a drag coefficient, a peak temperature — not a global average, which converges too easily).
    The representative cell size is ``h`` when the levels give one, and ``cells**(-1/3)`` otherwise; pass ``sizes``
    for a family refined in fewer than three directions (an extruded plate is ``cells**(-1/2)``), and ``razoes`` for
    the refinement ratios of a plan that already states them (:func:`~pinneapple_simulation.meshing.estudo_de_refino`
    returns them as ``razoes``).

    Returns ``{"quantity", "tolerance", "levels", "razoes", "p", "gci", "extrapolated", "adequate", "classification",
    "recommended", "note"}``: ``levels`` is coarse to fine, with each level's relative error against the extrapolated
    value; ``recommended`` is the coarsest level whose error is inside the tolerance (the finest when none is).
    """
    tol = float(tolerance)
    if not 0 < tol < 1:
        raise ValueError(f"tolerance is a relative error in (0, 1); got {tol}")
    if len(levels) < 3:
        raise ValueError("a mesh-independence study needs at least three meshes (that is what the GCI requires)")
    rows = [_level(d, i) for i, d in enumerate(levels)]
    names = [r["name"] for r in rows]
    if len(set(names)) != len(names):
        raise ValueError(f"levels need distinct names; got {names}")
    h = _sizes(rows, sizes)
    order = sorted(range(len(rows)), key=lambda i: h[i])            # fine first (smallest representative size)
    rows = [rows[i] for i in order]
    h = [h[i] for i in order]
    values = [r["value"] for r in rows]
    r = list(razoes) if razoes else [h[i + 1] / h[i] for i in range(len(h) - 1)]
    if len(r) != len(rows) - 1:
        raise ValueError(f"{len(r)} refinement ratios for {len(rows)} meshes: {len(rows) - 1} are needed")
    if min(r) <= 1.0:
        raise ValueError(f"every refinement ratio must be above 1 (the next mesh is coarser); got {r}")

    from pinneapple_analysis.validation.mesh_adequacy import indice_convergencia

    g = indice_convergencia(values, r)
    extrapolated = g.get("extrapolado")
    errors = [None if extrapolated in (None, 0) else abs(v - extrapolated) / abs(extrapolated) for v in values]
    gci = g.get("gci")
    classification = _classify(gci, g, tol)
    adequate = classification == "converged"
    for row, err, hh in zip(rows, errors, h, strict=True):
        row["h"] = float(hh)
        row["error_vs_extrapolated"] = err
    recommended = _recommend(rows, errors, tol)
    out: dict[str, Any] = {
        "quantity": quantity, "tolerance": tol,
        "levels": [{"name": r_["name"], "cells": r_["cells"], "h": r_["h"], "value": r_["value"],
                    "error_vs_extrapolated": r_["error_vs_extrapolated"]} for r_ in reversed(rows)],
        "razoes": [float(x) for x in r], "p": g.get("p"), "gci": gci, "extrapolated": extrapolated,
        "monotonic": g.get("monotonico"), "adequate": adequate, "classification": classification,
        "recommended": recommended, "note": CLASSIFICATIONS[classification],
    }
    if gci is not None and g.get("p"):
        out["note"] += f" (fine-mesh GCI {100 * gci:.1f} %, observed order {g['p']:.2f})"
    return out


def _level(d: Mapping[str, Any], i: int) -> dict[str, Any]:
    value = d.get("value", d.get("quantity"))
    if value is None:
        raise ValueError(f"level {i} has no 'value': the grid-convergence index is of a number, and which number is "
                         "the caller's choice")
    out = {"name": str(d.get("name", f"mesh-{i}")), "value": float(value),
           "cells": None if d.get("cells") is None else int(d["cells"]), "h": d.get("h")}
    if out["h"] is not None and not float(out["h"]) > 0:
        raise ValueError(f"{out['name']}: h must be positive (a representative cell size), got {out['h']}")
    if out["cells"] is None and out["h"] is None:
        raise ValueError(f"{out['name']}: give the cell count or the representative size h (or pass sizes=)")
    return out


def _sizes(rows: Sequence[Mapping[str, Any]], sizes: Sequence[float] | None) -> list[float]:
    if sizes is not None:
        s = [float(x) for x in sizes]
        if len(s) != len(rows):
            raise ValueError(f"{len(s)} sizes for {len(rows)} meshes")
        if min(s) <= 0:
            raise ValueError("every representative size must be positive")
        return s
    if all(r["h"] is not None for r in rows):
        return [float(r["h"]) for r in rows]
    return [float(r["cells"]) ** (-1.0 / 3.0) for r in rows]


def _classify(gci: float | None, g: Mapping[str, Any], tolerance: float) -> str:
    if gci == 0.0 and g.get("monotonico"):
        return "indistinguishable"
    if not g.get("monotonico"):
        return "oscillatory"
    p = g.get("p")
    if p is None or not math.isfinite(float(p)) or float(p) <= 0:
        return "no_asymptotic_range" if g.get("monotonico") else "oscillatory"
    if gci is None:
        return "no_asymptotic_range"
    return "converged" if gci <= tolerance else "not_converged"


def _recommend(rows: Sequence[Mapping[str, Any]], errors: Sequence[float | None], tolerance: float) -> dict[str, Any]:
    """The coarsest level whose error against the extrapolated value is inside the tolerance (the finest if none)."""
    for row, err in zip(reversed(rows), reversed(errors), strict=True):     # coarse first
        if err is not None and err <= tolerance:
            return {"name": row["name"], "cells": row["cells"], "error": err,
                    "note": f"within {100 * tolerance:g} % of the extrapolated value"}
    finest = rows[0]
    return {"name": finest["name"], "cells": finest["cells"], "error": errors[0],
            "note": f"no mesh is within {100 * tolerance:g} % of the extrapolated value: the finest is the best there "
                    "is, and its uncertainty is the GCI"}
