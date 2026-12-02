"""Independent pointwise mechanics comparison for FormaMech predictions.

Reference fields must be independently computed and mapped to the prediction
vertices in the same units, stress measure and load case. This is a case-level
accuracy check, not a model-wide qualification.
"""
from __future__ import annotations

import numpy as np

from .surrogate_gates import SurrogateGateReport, SurrogateGateResult


def compare_formamech(prediction, reference, *, displacement_tol,
                      stress_tol, coordinate_tol=1e-8, absolute_floor=1e-12):
    """Compare aligned fields and return native VeriPhysics gate results.

    Reference provenance is supplied by the caller; this routine cannot
    authenticate solver independence. Never infer domain-wide approval.
    """
    for value in (displacement_tol, stress_tol, coordinate_tol, absolute_floor):
        if not np.isfinite(value) or value <= 0:
            raise ValueError("Tolerances must be finite and positive")
    report = SurrogateGateReport(model="FormaMech", field="u,P_served")
    def gate(name, passed, detail, value=None, tolerance=None):
        report.results.append(SurrogateGateResult(name, passed, value, tolerance, detail,
                              tool="pinneapple_veriphysics.formamech"))
    gate("envelope", prediction.get("verdict") == "IN_DOMAIN", "Upstream envelope")
    try:
        p, r = prediction["vertices"], reference["vertices"]
        if prediction["units"] != reference["units"]:
            raise ValueError("Unit declarations differ")
        if not reference.get("solver") or reference["solver"].lower() in {"formamech", "piginot"}:
            raise ValueError("Independent reference solver identity required")
        if not reference.get("converged") is True:
            raise ValueError("Reference convergence not established")
        if not reference.get("case_id") or reference["case_id"] != prediction.get("case_id"):
            raise ValueError("Load/geometry/material case identity mismatch")
        x, y = (np.asarray(v["coordinates"], dtype=float) for v in (p, r))
        if x.shape != y.shape or x.ndim != 2 or not x.size or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Invalid coordinate correspondence")
        error = float(np.max(np.abs(x-y)))
        gate("coordinates", error <= coordinate_tol, "Aligned vertices", error, coordinate_tol)
        for field, tol in (("u", displacement_tol), ("P_served", stress_tol)):
            a, b = (np.asarray(v[field], dtype=float) for v in (p, r))
            if a.shape != b.shape or a.ndim < 2 or a.shape[0] != len(x) or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError(f"Invalid {field} arrays")
            error = float(np.linalg.norm(a-b) / max(np.linalg.norm(b), absolute_floor))
            gate(field, np.isfinite(error) and error <= tol, "Normalized field L2", error, tol)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        gate("reference_contract", False, str(exc))
    return report
