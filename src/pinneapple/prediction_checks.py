"""Prediction-local physical checks; custom residuals must declare physical meaning."""

import numpy as np


def verify_prediction(prediction, *, checks):
    fields = np.asarray(prediction["fields"])
    points = np.asarray(prediction["coordinates"])
    if fields.ndim != 2 or points.ndim != 2 or len(fields) != len(points) or not fields.size:
        raise ValueError("Expected aligned nodal fields")
    if not checks:
        raise ValueError("Declare required physical checks")
    reports = []
    for name, (evaluate, tolerance) in checks.items():
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("Invalid check tolerance")
        try:
            if not np.isfinite(fields).all() or not np.isfinite(points).all():
                raise ValueError("Nonfinite prediction")
            residual = np.asarray(evaluate(prediction), dtype=float)
            if not residual.size or not np.isfinite(residual).all():
                raise ValueError("Missing or nonfinite residual")
            value = float(np.max(np.abs(residual)))
            reports.append(
                {
                    "name": name,
                    "value": value,
                    "tolerance": tolerance,
                    "status": "PASS" if value <= tolerance else "FAIL",
                }
            )
        except Exception as exc:
            reports.append(
                {"name": name, "status": "NOT_EVALUATED", "error": f"{type(exc).__name__}: {exc}"}
            )
    statuses = {r["status"] for r in reports}
    return {
        "status": "REJECTED"
        if "FAIL" in statuses
        else "NOT_EVALUATED"
        if "NOT_EVALUATED" in statuses
        else "CHECKS_PASSED",
        "checks": reports,
        "reference_accuracy_evaluated": False,
        "approved_for_prediction": False,
    }
