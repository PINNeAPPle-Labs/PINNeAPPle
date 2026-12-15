"""Explicit held-out prediction verification; no approval from missing gates."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CaseVerification:
    status: str
    reports: tuple


def verify_cases(cases, *, required=("accuracy", "boundary", "residual"), options=None):
    """Cases supply case_id, field, predicted and independent reference bundles.

    Options are forwarded to native surrogate gates; caller declares the physics
    and tolerances. APPROVED means only the declared checks passed.
    """
    from pinneapple_veriphysics.surrogate_gates import run_surrogate_gates

    cases, required = tuple(cases), tuple(required)
    if not cases or not required or len(set(required)) != len(required):
        raise ValueError("Nonempty cases and unique required gates are necessary")
    if not set(required) <= {"accuracy", "boundary", "residual", "conservation"}:
        raise ValueError("Unknown required gate")
    keys = [(c["case_id"], c["field"]) for c in cases]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate case/field")
    reports = []
    failed, missing = False, False
    for case in cases:
        try:
            kwargs = dict(options or {})
            kwargs.update(case.get("options", {}))
            kwargs.update(field=case["field"], reference=case["reference"], gates=required)
            if case["reference"] is None or case["reference"] is case["predicted"]:
                raise ValueError("Independent reference required")
            report = run_surrogate_gates(case["predicted"], **kwargs)
            for name in required:
                gate = report.get(name)
                if gate is None or gate.passed is None:
                    missing = True
                elif not gate.passed or gate.value is None or not math.isfinite(gate.value):
                    failed = True
            reports.append({"case_id": case["case_id"], **report.to_dict()})
        except Exception as exc:
            missing = True
            reports.append(
                {
                    "case_id": case["case_id"],
                    "field": case["field"],
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    return CaseVerification(
        "REJECTED" if failed else "NOT_EVALUATED" if missing else "APPROVED", tuple(reports)
    )
