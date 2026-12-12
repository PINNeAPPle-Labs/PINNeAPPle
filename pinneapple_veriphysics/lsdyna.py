"""Experimental crash checks; internal consistency is not independent validation."""
import numpy as np

from .check_record import CheckReport, CheckResult
from .ledger import EvidenceLedger, sha256_json


def verify_crash(histories: dict, limits: dict):
    """Evaluate aligned histories in consistent units with explicit case-specific limits.

    energy_reference must include external work and initial energy; energy_total
    must follow the same accounting convention. Other ratios are supplied by
    the caller using documented solver conventions.
    """
    ledger = EvidenceLedger()
    digest = sha256_json({"histories": histories, "limits": limits})
    results = []
    checks = {
        "energy_balance": ("energy_total", "energy_reference"),
        "hourglass_ratio": ("hourglass_ratio",),
        "mass_scaling_ratio": ("mass_scaling_ratio",),
        "contact_penetration": ("contact_penetration",),
        "reference_curve_error": ("reference_curve_error",),
    }
    for name, keys in checks.items():
        if name not in limits or any(k not in histories for k in keys):
            results.append(CheckResult(name, "not run", message="Missing history or tolerance"))
            continue
        limit = float(limits[name])
        if not np.isfinite(limit) or limit < 0:
            raise ValueError(f"Invalid limit: {name}")
        with ledger.run(name, inputs_sha256=digest, tool="lsdyna.verify_crash") as entry:
            arrays = [np.asarray(histories[k], dtype=float) for k in keys]
            valid = all(a.ndim == 1 and a.size and np.isfinite(a).all() for a in arrays)
            if valid and len(arrays) == 2:
                a, ref = arrays
                valid = a.shape == ref.shape and np.max(np.abs(ref)) > 0
                value = float(np.max(np.abs(a-ref))/np.max(np.abs(ref))) if valid else None
            elif valid:
                valid = bool(np.all(arrays[0] >= 0))
                value = float(np.max(arrays[0])) if valid else None
            else:
                value = None
            if value is None:
                entry.outputs = {"reason": "Invalid or incompatible histories"}
                results.append(CheckResult(name, "not run", message="Invalid histories"))
                continue
            entry.passed = value <= limit
            entry.outputs = {"value": value, "threshold": limit}
            results.append(CheckResult(name, "pass" if entry.passed else "fail", value, limit,
                                       evidence=(name,)))
    report = CheckReport.of("LS-DYNA crash checks", results, notes=("Not independent validation",))
    return {"report": report.to_dict(), "ledger": ledger.to_dict(),
            "input_sha256": digest, "all_checks_pass": ledger.admits(checks, inputs_sha256=digest),
            "validation": "UNVERIFIED"}
