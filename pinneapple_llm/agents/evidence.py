"""Conservative interpretation of recorded native checks."""
import json

# Only codes confirmed in native workflow output are accepted here.
NATIVE_CHECKS = {
    "engineering_couple": frozenset({"coupling.convergence", "coupling.monolithic", "closed_form"}),
    "engineering_rom": frozenset(f"{method}.{check}" for method in
        ("pod_galerkin", "dmd", "opinf") for check in
        ("interpolation", "extrapolation", "stability", "invariant", "speedup")),
    "reason_check": frozenset({"reason.passed"}),
}

def collect_checks(tool, result):
    try:
        data = json.loads(result)
    except (ValueError, TypeError):
        return {}
    if not isinstance(data, dict):
        return {}
    if tool == "reason_check":
        value = data.get("passed")
        return {"reason.passed": "pass" if value is True else "fail" if value is False else "unknown"}
    allowed = NATIVE_CHECKS.get(tool, frozenset())
    checks = {}
    for item in data.get("checks", []):
        if not isinstance(item, dict) or item.get("code") not in allowed:
            continue
        code = item["code"]
        status = item.get("status")
        status = status if status in ("pass", "fail") else "unknown"
        if code in checks and checks[code] != status:
            status = "fail" if "fail" in (checks[code], status) else "unknown"
        checks[code] = status
    return checks

def verification_status(required, recorded):
    failed = sorted(code for code in required if recorded.get(code) == "fail")
    missing = sorted(code for code in required if recorded.get(code) not in ("pass", "fail"))
    return {"status": "REJECT" if failed else "NOT VERIFIED" if missing else "CHECKS PASSED",
            "failed": failed, "missing": missing}
